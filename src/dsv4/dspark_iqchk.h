#pragma once
// [dsv4-dspark-iq] The host side of DSV4_DSPARK_IQCHK=1 (dsv4.cu dspark_iq_check: a debug check of the native i-quant
// drafter MoE on the GPU): one block of one draft stage computed again from fp32 weights and compared with what the
// kernels wrote. No CUDA call in here, so tests/dspark_iq_unit.cpp runs it against a host model of the kernels.
//
// The reference weights are decoded from the drafter file's GGUF bytes (gg_repack + gg_deq_mat), the products are
// plain dot products in double. Per routed choice (row r, choice t, expert ids[r * TOPK + t]):
//   gate / up:  gu[rk][0 .. INTER) = w1 . x[r],  gu[rk][INTER .. 2 INTER) = w3 . x[r]
//   down:       yx[rk][0 .. D) = w2 . h[rk]            (h = the kernels' own k_moe_glu output, taken as it is)
// each against two inputs:
//  - the kernels' int8 activations (value = q * the scale of its 32). Only float rounding may differ, so every single
//    output is held to it: its error is at most DSP_IQCHK_LQ of the RMS of its matrix's reference outputs (one wrong
//    256-weight block moves one output by about a fifth of that RMS; an error summed over a matrix would hide it);
//  - the fp32 activations: adds the int8 rounding of gg_q8x_launch, an error in every output, so the relative L2 error
//    over all outputs is held to DSP_IQCHK_LF.
// A choice with the router's padding id (not in 0 .. nexp) must have a zero down output.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "gguf_iq.h"

namespace dsv4 {

constexpr double DSP_IQCHK_LQ = 1e-3, DSP_IQCHK_LF = 5e-2;
struct DspIqChk {
    int routed = 0, padded = 0;
    double rq[2] = {0, 0};   // int8 activations: the worst single output error / RMS of its matrix's reference outputs;
                             // [0] gate / up, [1] down
    double rf[2] = {0, 0};   // fp32 activations: the relative L2 error over all outputs
    bool ok = false;
    std::string bad;         // why not ("" = ok)
};
// xf: the drafter's expert format (gg_expert_fmt). raw(e, m): the GGUF bytes of expert e's matrix m (0 w1, 1 w3, 2 w2).
// x [R][D], xq / xs its int8 form; gu [R][TOPK][2 INTER]; hh [R][TOPK][INTER], hq / hs its int8 form; yx [R][TOPK][D]
inline DspIqChk dsp_iq_check(XFmt xf, int R, int nexp, const int* ids, const std::function<const uint8_t*(int, int)>& raw,
                             const float* x, const int8_t* xq, const float* xs, const float* gu, const float* hh,
                             const int8_t* hq, const float* hs, const float* yx) {
    DspIqChk c;
    const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
    std::vector<uint8_t> rp;
    std::vector<float> wf;
    std::vector<double> vq, vf;      // one input vector: the int8 activations' values, the fp32 ones
    double ef[2] = {}, nf[2] = {};   // fp32 activations: squared error / squared reference
    bool badq[2] = {false, false};
    char b[240];
    for (int r = 0; r < R; r++)
        for (int t = 0; t < TOPK; t++) {
            const size_t rk = (size_t)r * TOPK + t;
            const int e = ids[rk];
            if (e < 0 || e >= nexp) {   // the router's padding id: no expert ran, the down output stays zero
                c.padded++;
                for (int i = 0; i < D && c.bad.empty(); i++)
                    if (yx[rk * D + i] != 0.f) {
                        snprintf(b, sizeof b, "row %d choice %d is padding (id %d) but its down output %d is %g", r, t, e, i,
                                 (double)yx[rk * D + i]);
                        c.bad = b;
                    }
                continue;
            }
            c.routed++;
            for (int m = 0; m < 3; m++) {
                const XFmt mf = mat_fmt(xf, m);
                const int N = Nm[m], K = Km[m];
                rp.resize(mat_bytes(mf, N, K));
                wf.resize((size_t)N * K);
                gg_repack(mf, raw(e, m), N, K, rp.data());
                gg_deq_mat(mf, rp.data(), rp.data() + (size_t)N * (K / 256) * gg_cbytes(mf), N, K, wf.data());
                const int dn = m == 2;   // gate / up read the row's x, down reads the choice's h
                const float* in_f = dn ? hh + rk * INTER : x + (size_t)r * D;
                const int8_t* in_q = dn ? hq + rk * INTER : xq + (size_t)r * D;
                const float* in_s = dn ? hs + rk * INTER / 32 : xs + (size_t)r * D / 32;
                const float* out = dn ? yx + rk * D : gu + rk * 2 * INTER + (size_t)m * INTER;
                vq.resize(K);
                vf.resize(K);
                for (int j = 0; j < K; j++) {
                    vq[j] = (double)in_q[j] * (double)in_s[j / 32];
                    vf[j] = (double)in_f[j];
                }
                double worst = 0, sq = 0;
                bool nan = false;
                for (int n = 0; n < N; n++) {
                    const float* wr = &wf[(size_t)n * K];
                    double aq = 0, af = 0;
                    for (int j = 0; j < K; j++) {
                        aq += (double)wr[j] * vq[j];
                        af += (double)wr[j] * vf[j];
                    }
                    const double dq = std::fabs((double)out[n] - aq);
                    nan |= !(dq == dq);
                    if (dq > worst) worst = dq;
                    sq += aq * aq;
                    ef[dn] += ((double)out[n] - af) * ((double)out[n] - af);
                    nf[dn] += af * af;
                }
                const double rms = std::sqrt(sq / N), rel = worst / (rms > 0 ? rms : 1e-300);
                if (rel > c.rq[dn]) c.rq[dn] = rel;
                if ((nan || !(rms > 0) || !(rel <= DSP_IQCHK_LQ)) && !badq[dn] && c.bad.empty()) {
                    badq[dn] = true;
                    snprintf(b, sizeof b, "%s, row %d choice %d (expert %d): an output is off by %.3g of the reference's RMS "
                             "%.3g with the int8 activations (limit %g)%s", dn ? "down" : m ? "up" : "gate", r, t, e, rel, rms,
                             DSP_IQCHK_LQ, nan ? "; not a number" : "");
                    c.bad = b;
                }
            }
        }
    for (int k = 0; k < 2; k++) c.rf[k] = std::sqrt(ef[k] / (nf[k] > 0 ? nf[k] : 1e-300));
    if (!c.bad.empty()) return c;
    if (c.routed == 0) c.bad = "no routed choice in the block";
    else
        for (int k = 0; k < 2 && c.bad.empty(); k++)   // (written so that a NaN fails)
            if (!(c.rf[k] <= DSP_IQCHK_LF)) {
                snprintf(b, sizeof b, "%s: relative L2 error %.3g with the fp32 activations (limit %g)", k ? "down" : "gate / up",
                         c.rf[k], DSP_IQCHK_LF);
                c.bad = b;
            }
    c.ok = c.bad.empty();
    return c;
}

}  // namespace dsv4
