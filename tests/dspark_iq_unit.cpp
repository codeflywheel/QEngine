// CPU-only unit test of the native i-quant DSpark drafter [dsv4-dspark-iq], on the engine's own host code:
//  1. decode: synthetic blocks of IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S, also in the two row shapes of an expert
//     (tests/dspark_iq_golden.h), through gg_repack + gg_deq_mat (src/dsv4/gguf_iq.h, the layout the drafter's experts
//     get in VRAM) are bit-identical to the independent reference decoder tests/iq_decode_ref.py;
//  2. the option defaults (Options: --dspark-iq off, no --dspark-name; nothing else of the drafter changed);
//  3. the format codes of dspark_fmt.h are dsv4.h's XFmt, and the expert sizes the drafter's VRAM is planned with;
//  4. the reference of the GPU check DSV4_DSPARK_IQCHK (src/dsv4/dspark_iqchk.h) against a host model of the drafter's
//     MoE kernels: it passes what the kernels must write and fails on a wrong weight byte, output, layout or padding.
// dsv4.h includes the CUDA headers: built with the host-only stand-ins of tests/cuda_stub (no toolkit needed):
//   g++ -std=c++20 -O1 -Isrc -Itests/cuda_stub tests/dspark_iq_unit.cpp -o /tmp/diu && /tmp/diu
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "dsv4/dspark_fmt.h"
#include "dsv4/dspark_iqchk.h"
#include "dsv4/gguf_iq.h"

using namespace dsv4;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

struct Golden {
    const char *name, *type;
    int n, k;
    const char* src;
    uint64_t fnv;
    uint32_t head[8];
    const char* hex;
};
#define DSP_IQ_CASE(name, type, n, k, src, fnv, h0, h1, h2, h3, h4, h5, h6, h7, hex) \
    {name, type, n, k, src, fnv, {h0, h1, h2, h3, h4, h5, h6, h7}, hex},
static const Golden goldens[] = {
#include "dspark_iq_golden.h"
};

static std::vector<uint8_t> unhex(const char* s) {
    std::vector<uint8_t> v;
    auto nib = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (size_t i = 0; s[i] && s[i + 1]; i += 2) v.push_back((uint8_t)(nib(s[i]) << 4 | nib(s[i + 1])));
    return v;
}
static uint64_t fnv64(const float* y, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* p = (const uint8_t*)y;
    for (size_t i = 0; i < n * 4; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static void decode() {
    int ncase = 0, nrow = 0, ncol = 0;
    for (const Golden& g : goldens) {
        ncase++;
        nrow += g.k == D;        // a row of a gate / up matrix
        ncol += g.k == INTER;    // a row of a down matrix
        EXPECT(!strncmp(g.src, "synthetic", 9));   // no model weights in the repo
        const int code = dsp_iq_code(g.type);
        EXPECT(code >= XF_IQ2XXS && code <= XF_IQ3S);
        const XFmt mf = (XFmt)code;
        const std::vector<uint8_t> raw = unhex(g.hex);
        size_t want = 0;
        EXPECT(dsp_dtype_bytes(g.type, (size_t)g.n * g.k, &want) && raw.size() == want);
        EXPECT(raw.size() == mat_bytes(mf, g.n, g.k));   // the engine layout keeps the byte count
        std::vector<uint8_t> eng(raw.size());
        gg_repack(mf, raw.data(), g.n, g.k, eng.data());
        std::vector<float> y((size_t)g.n * g.k);
        const size_t codes = (size_t)g.n * (g.k / 256) * gg_cbytes(mf);
        gg_deq_mat(mf, eng.data(), eng.data() + codes, g.n, g.k, y.data());
        const uint64_t h = fnv64(y.data(), y.size());
        uint32_t head[8];
        memcpy(head, y.data(), sizeof head);
        const bool ok = h == g.fnv && !memcmp(head, g.head, sizeof head);
        if (!ok) {
            fprintf(stderr, "FAIL decode %s (%s, %s): digest %016llx, reference %016llx; first values", g.name, g.type, g.src,
                    (unsigned long long)h, (unsigned long long)g.fnv);
            for (int i = 0; i < 8; i++) fprintf(stderr, " %08x/%08x", head[i], g.head[i]);
            fprintf(stderr, "\n");
            fails++;
        }
        // a repacked matrix is not the raw one (the d move), and unrepacked bytes decode differently: the check sees it
        std::vector<float> z((size_t)g.n * g.k);
        gg_deq_mat(mf, raw.data(), raw.data() + codes, g.n, g.k, z.data());
        EXPECT(fnv64(z.data(), z.size()) != g.fnv);
    }
    EXPECT(ncase >= 8 && nrow >= 2 && ncol >= 2);
    int types = 0;
    for (const char* t : {"IQ2_XXS", "IQ2_S", "IQ3_XXS", "IQ3_S"})
        for (const Golden& g : goldens)
            if (!strcmp(g.type, t)) { types++; break; }
    EXPECT(types == 4);
}

static void defaults() {
    const Options o;
    EXPECT(o.dspark_iq == 0);         // the native i-quant drafter is opt-in
    EXPECT(o.dspark_name.empty());    // no tagged drafter unless named
    EXPECT(o.dspark_xf == 0);         // set by the loader only
    EXPECT(o.dspark_cb3_name.empty());   // set by the loader only (a pack's file stays draft_cb3.bin)
    EXPECT(o.dspark == 0 && o.dspark_n == 5 && o.dspark_cb3 == 1 && o.dspark_adapt == 0 && o.dspark_tau == 0.f);
    EXPECT(o.dspark_dir.empty());
}

static void formats() {
    EXPECT(dsp_iq_code("IQ2_XXS") == XF_IQ2XXS && dsp_iq_code("IQ3_XXS") == XF_IQ3XXS);
    EXPECT(dsp_iq_code("IQ2_S") == XF_IQ2S && dsp_iq_code("IQ3_S") == XF_IQ3S);
    for (const char* t : {"IQ2_XXS", "IQ2_S", "IQ3_XXS", "IQ3_S"}) {   // the container's size rule = the GGUF block table
        int bw = 0, bb = 0;
        gg_type_block(gg_type_of((XFmt)dsp_iq_code(t)), bw, bb);
        size_t nb = 0;
        EXPECT(dsp_dtype_bytes(t, 256, &nb) && (int)nb == bb && bw == 256);
        EXPECT(!strcmp(gg_type_name(gg_type_of((XFmt)dsp_iq_code(t))), t));
    }
    // the drafter's expert format: gate / up / down per matrix (as the main model's GGUF experts)
    const XFmt x2 = gg_expert_fmt(XF_IQ2XXS, XF_IQ2XXS, XF_IQ2XXS);
    EXPECT(mat_fmt(x2, 0) == XF_IQ2XXS && mat_fmt(x2, 1) == XF_IQ2XXS && mat_fmt(x2, 2) == XF_IQ2XXS);
    EXPECT(expert_bytes(x2) == (size_t)3 * 3041280);   // an IQ2_XXS drafter (e.g. dspark-xs2): 3 x 3041280 bytes per expert
    const XFmt xm = gg_expert_fmt(XF_IQ3XXS, XF_IQ3XXS, XF_IQ3S);
    EXPECT(mat_fmt(xm, 0) == XF_IQ3XXS && mat_fmt(xm, 2) == XF_IQ3S);
    EXPECT(expert_bytes(xm) == (size_t)2 * 2304 * 20 * 98 + (size_t)5120 * 9 * 110);
    // 3 stages x 128 experts: IQ2_XXS against the FP4 the drafter's VRAM was planned with before
    EXPECT((size_t)384 * expert_bytes(x2) == 3503554560ull);
    EXPECT((size_t)384 * expert_bytes(XF_FP4) == 7219445760ull);
}

// ---- the GPU check's reference (dspark_iqchk.h) against a host model of the drafter MoE on the i-quant branch
// (dsv4.cu moe_draft): x -> int8 per 32 (k_q8x) -> gate / up from the experts' i-quant bytes (k_moe_gq2: the int8
// activations times the decoded weights) -> h = w * silu(min(g, 10)) * clamp(u, +-10) (k_moe_glu) -> int8 per 32 ->
// down. The model computes in float, as the kernels do; the check's reference in double from fp32 weights.
struct Rng {
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); }
    float uni() { return (float)(next() & 0xffffff) / 8388608.f - 1.f; }   // [-1, 1)
};
static void q8x(const float* x, size_t n, int8_t* q, float* sc) {   // gguf_gpu.cuh k_q8x
    for (size_t g = 0; g < n / 32; g++) {
        float m = 0;
        for (int j = 0; j < 32; j++) m = std::max(m, std::fabs(x[g * 32 + j]));
        const float id = m > 1e-30f ? 127.f / m : 0.f;
        sc[g] = m / 127.f;
        for (int j = 0; j < 32; j++) q[g * 32 + j] = (int8_t)std::nearbyint(x[g * 32 + j] * id);
    }
}
struct Block {   // one block of R rows as the card holds it after moe_draft's i-quant branch
    int R;
    std::vector<int> ids;
    std::vector<float> x, xs, gu, hh, hs, yx, w;
    std::vector<int8_t> xq, hq;
};
static std::vector<float> deq(XFmt mf, const uint8_t* raw, int N, int K) {
    std::vector<uint8_t> rp(mat_bytes(mf, N, K));
    std::vector<float> y((size_t)N * K);
    gg_repack(mf, raw, N, K, rp.data());
    gg_deq_mat(mf, rp.data(), rp.data() + (size_t)N * (K / 256) * gg_cbytes(mf), N, K, y.data());
    return y;
}
static Block kernel_model(XFmt xf, int R, const std::vector<int>& ids, const std::function<const uint8_t*(int, int)>& raw,
                          int nexp, uint64_t seed) {
    Block b;
    b.R = R;
    b.ids = ids;
    const size_t nx = (size_t)R * D, nh = (size_t)R * TOPK * INTER;
    b.x.resize(nx); b.xq.resize(nx); b.xs.resize(nx / 32);
    b.gu.assign(2 * nh, 0.f); b.hh.assign(nh, 0.f); b.hq.resize(nh); b.hs.resize(nh / 32);
    b.yx.assign((size_t)R * TOPK * D, 0.f); b.w.resize((size_t)R * TOPK);
    Rng g{seed};
    // (weights of random code bytes are large, some thousands per value: activations of 1e-4 keep the gate inside
    // the +-10 clamp, so h is neither all zero nor all saturated)
    for (float& v : b.x) v = 1e-4f * g.uni() * (1.f + 3.f * (g.next() % 7 == 0));   // (some outliers per group of 32)
    for (float& v : b.w) v = 0.2f + 0.3f * std::fabs(g.uni());
    q8x(b.x.data(), nx, b.xq.data(), b.xs.data());
    for (int r = 0; r < R; r++)
        for (int t = 0; t < TOPK; t++) {
            const size_t rk = (size_t)r * TOPK + t;
            const int e = ids[rk];
            if (e < 0 || e >= nexp) continue;   // padding: gu is never read, h = 0, the down output stays 0
            for (int m = 0; m < 2; m++) {
                const std::vector<float> W = deq(mat_fmt(xf, m), raw(e, m), INTER, D);
                for (int n = 0; n < INTER; n++) {
                    float a = 0;
                    for (int j = 0; j < D; j++) a += W[(size_t)n * D + j] * ((float)b.xq[(size_t)r * D + j] * b.xs[((size_t)r * D + j) / 32]);
                    b.gu[rk * 2 * INTER + (size_t)m * INTER + n] = a;
                }
            }
            for (int n = 0; n < INTER; n++) {
                const float gg = std::min(b.gu[rk * 2 * INTER + n], 10.f);
                const float uu = std::min(std::max(b.gu[rk * 2 * INTER + INTER + n], -10.f), 10.f);
                b.hh[rk * INTER + n] = b.w[rk] * (gg / (1.f + std::exp(-gg)) * uu);
            }
        }
    q8x(b.hh.data(), nh, b.hq.data(), b.hs.data());
    for (int r = 0; r < R; r++)
        for (int t = 0; t < TOPK; t++) {
            const size_t rk = (size_t)r * TOPK + t;
            const int e = ids[rk];
            if (e < 0 || e >= nexp) continue;
            const std::vector<float> W = deq(mat_fmt(xf, 2), raw(e, 2), D, INTER);
            for (int n = 0; n < D; n++) {
                float a = 0;
                for (int j = 0; j < INTER; j++) a += W[(size_t)n * INTER + j] * ((float)b.hq[rk * INTER + j] * b.hs[(rk * INTER + j) / 32]);
                b.yx[rk * D + n] = a;
            }
        }
    return b;
}
static DspIqChk chk(XFmt xf, const Block& b, const std::function<const uint8_t*(int, int)>& raw, int nexp) {
    return dsp_iq_check(xf, b.R, nexp, b.ids.data(), raw, b.x.data(), b.xq.data(), b.xs.data(), b.gu.data(), b.hh.data(),
                        b.hq.data(), b.hs.data(), b.yx.data());
}
static void gpu_check_reference(XFmt xf, uint64_t seed, bool full) {
    constexpr int NEXP = 4;   // experts of the toy stage; the padding id is NEXP (as DS_NE in the engine)
    const int Nm[3] = {INTER, INTER, D}, Km[3] = {D, D, INTER};
    Rng g{seed};
    std::vector<uint8_t> bytes[NEXP][3];
    for (int e = 0; e < NEXP; e++)
        for (int m = 0; m < 3; m++) {
            const XFmt mf = mat_fmt(xf, m);
            const int cb = gg_cbytes(mf) + 2;   // a GGUF block: fp16 d, then the code bytes
            std::vector<uint8_t>& v = bytes[e][m];
            v.resize(mat_bytes(mf, Nm[m], Km[m]));
            for (uint8_t& c : v) c = (uint8_t)g.next();
            for (size_t blk = 0; blk < v.size() / cb; blk++) {   // d: fp16 0.5 .. 2 (a finite scale per block)
                const uint16_t d = (uint16_t)(0x3800 + g.next() % 0x800);
                memcpy(&v[blk * cb], &d, 2);
            }
        }
    const std::function<const uint8_t*(int, int)> raw = [&](int e, int m) { return (const uint8_t*)bytes[e][m].data(); };
    // 2 rows of a TOPK-wide routing table as k_route_d fills it: routed choices first, then the padding id
    const std::vector<int> ids = {2, 0, NEXP, NEXP, NEXP, NEXP, 1, NEXP, NEXP, NEXP, NEXP, NEXP};
    const Block b = kernel_model(xf, 2, ids, raw, NEXP, seed + 1);
    DspIqChk c = chk(xf, b, raw, NEXP);
    if (!c.ok) fprintf(stderr, "gpu_check_reference: %s\n", c.bad.c_str());
    if (getenv("DSP_IQ_UNIT_V"))
        fprintf(stderr, "gpu_check_reference: worst output / RMS %.3g %.3g, relative L2 (fp32 activations) %.3g %.3g\n", c.rq[0],
                c.rq[1], c.rf[0], c.rf[1]);
    EXPECT(c.ok && c.bad.empty() && c.routed == 3 && c.padded == 9);
    // with the int8 activations every output agrees to float rounding; with the fp32 ones to the int8 rounding: both
    // far inside their limits, and the second is really the looser one (not the same number twice)
    EXPECT(c.rq[0] < DSP_IQCHK_LQ / 5 && c.rq[1] < DSP_IQCHK_LQ / 5 && c.rf[0] < DSP_IQCHK_LF / 2 && c.rf[1] < DSP_IQCHK_LF / 2);
    EXPECT(c.rf[0] > 1e-4 && c.rf[1] > 1e-4);
    float hmax = 0;   // (the model's h is a real signal: not all zero, not all at the clamp)
    for (int n = 0; n < INTER; n++) hmax = std::max(hmax, std::fabs(b.hh[n]));
    EXPECT(hmax > 0);
    if (!full) return;
    // -- what the check must catch --
    {   // the rows' choices mixed up (row 1 computed with row 0's experts)
        Block w = b;
        for (int t = 0; t < TOPK; t++) std::swap(w.ids[t], w.ids[TOPK + t]);
        EXPECT(!chk(xf, w, raw, NEXP).ok);
    }
    // (the other rows on a block of one routed choice: each check decodes and multiplies three whole matrices)
    const std::vector<int> ids1 = {2, NEXP, NEXP, NEXP, NEXP, NEXP};
    const Block b1 = kernel_model(xf, 1, ids1, raw, NEXP, seed + 2);
    EXPECT(chk(xf, b1, raw, NEXP).ok);
    {   // one wrong 256-weight block in VRAM = the reference decoded from other bytes (one block of one gate row:
        // far too little to show in an error summed over the matrix)
        const size_t cb = gg_cbytes(mat_fmt(xf, 0)) + 2, at = ((size_t)7 * (D / 256) + 3) * cb + 2;
        for (size_t i = 0; i < cb - 2; i++) bytes[2][0][at + i] ^= 0x5a;
        const DspIqChk f = chk(xf, b1, raw, NEXP);
        EXPECT(!f.ok && f.bad.find("gate, row 0 choice 0 (expert 2)") != std::string::npos);
        for (size_t i = 0; i < cb - 2; i++) bytes[2][0][at + i] ^= 0x5a;
    }
    {   // a wrong down matrix (another expert's bytes: a slot table off by one)
        std::swap(bytes[2][2], bytes[3][2]);
        const DspIqChk f = chk(xf, b1, raw, NEXP);
        EXPECT(!f.ok && f.bad.find("down, row 0 choice 0 (expert 2)") != std::string::npos);
        std::swap(bytes[2][2], bytes[3][2]);
    }
    {   // one output never written (a kernel that skipped a row): up, then down
        Block w = b1;
        w.gu[INTER + 5] = 0.f;
        DspIqChk f = chk(xf, w, raw, NEXP);
        EXPECT(std::fabs(b1.gu[INTER + 5]) > 0 && !f.ok && f.bad.find("up, row 0 choice 0") != std::string::npos);
        w = b1;
        w.yx[100] = 0.f;
        f = chk(xf, w, raw, NEXP);
        EXPECT(std::fabs(b1.yx[100]) > 0 && !f.ok && f.bad.find("down, row 0 choice 0 (expert 2)") != std::string::npos);
    }
    {   // gate and up swapped in the output layout (w3 where w1 belongs)
        Block w = b1;
        for (int n = 0; n < INTER; n++) std::swap(w.gu[n], w.gu[INTER + n]);
        EXPECT(!chk(xf, w, raw, NEXP).ok);
    }
    {   // a padding choice that was written
        Block w = b1;
        w.yx[(size_t)4 * D + 9] = 1e-9f;
        const DspIqChk f = chk(xf, w, raw, NEXP);
        EXPECT(!f.ok && f.bad.find("padding") != std::string::npos && f.bad.find("choice 4") != std::string::npos);
    }
    {   // nothing routed (all padding), and a NaN: never "ok"
        Block w = b1;
        for (int& i : w.ids) i = NEXP;
        std::fill(w.yx.begin(), w.yx.end(), 0.f);
        const DspIqChk f = chk(xf, w, raw, NEXP);
        EXPECT(!f.ok && f.bad.find("no routed choice") != std::string::npos);
        w = b1;
        w.gu[3] = std::nanf("");
        EXPECT(!chk(xf, w, raw, NEXP).ok);
        w = b1;
        std::fill(w.xs.begin(), w.xs.end(), std::nanf(""));   // (k_q8x: a NaN in a group makes its scale NaN)
        EXPECT(!chk(xf, w, raw, NEXP).ok);
    }
}

int main() {
    decode();
    defaults();
    formats();
    gpu_check_reference(gg_expert_fmt(XF_IQ2XXS, XF_IQ2XXS, XF_IQ2XXS), 11, true);   // e.g. dspark-xs2
    gpu_check_reference(gg_expert_fmt(XF_IQ3XXS, XF_IQ3XXS, XF_IQ3S), 23, false);    // a down matrix of another type
    if (fails) { fprintf(stderr, "dspark_iq_unit: %d failure(s)\n", fails); return 1; }
    printf("dspark_iq_unit: ok (%zu decode cases)\n", sizeof goldens / sizeof goldens[0]);
    return 0;
}
