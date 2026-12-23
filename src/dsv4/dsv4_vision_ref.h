// [dsv4-vision] CPU reference of the DeepSeek-V4 vision tower (no GPU, no CUDA header): the rows a picture's span
// takes, computed from the vision container with nothing rounded between the stored weights and the output (double
// sums, float values). The GPU tower (dsv4_vision.cu) rounds at several places for speed, and so does every other
// implementation; the tower is sensitive enough that two correct implementations differ in single rows (a per-row
// cosine near 0.9 on flat synthetic pictures), so a GPU build is checked against THIS reference, not against another
// engine: tools/dsv4_vision_ref.cpp (encode / compare / gate) and tests/dsv4_vision_ref_unit.cpp.
//
// RefOpt can also round where an implementation does (per place: BF16, fp16 or not at all) and run the attention the
// way one does; `engine()` is what dsv4_vision.cu does (keep the two in step). That is how a deviation of the GPU
// tower is traced to one rounding place on the CPU. What that found (DeepSeek-V4.1-Flash, a 1,024-token screenshot,
// worst row / mean cosine against the unrounded tower): every value rounded to BF16 0.78 / 0.9989, whatever the
// softmax; the same places as fp16 0.996 / 0.99998. So the GPU tower keeps fp16, not BF16, between its layers.
// Not modelled: the GPU's own summation order, and its weights as fp16 (exact but below 2^-14: at most 2^-25 off).
//
// The arithmetic (DeepSeek's reference model, vision part): patches of p x p pixels, channel-major, (u / 255 - 0.5) /
// 0.5 as BF16 -> a linear layer; per block x += wo(attention(rmsnorm(x))) and x += w2(silu(gate) * up) with
// gate | up = w1(rmsnorm(x)); the attention has a 2D rotary position code (per head the first half of the dimensions
// pairs with the second; the first hd / 4 frequencies turn with the patch's row, the rest with its column); then a
// last rmsnorm, m x m patches unfolded to one row (zero past the grid), and the aligner w2(gelu(w1(.))).
#pragma once
#include "dsv4_vision_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace dsv4vis {

inline float ref_bf16_val(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
inline uint16_t ref_bf16_bits(float f) {   // round to nearest, ties to even (the engine's bfr)
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float ref_round_bf16(float f) { return ref_bf16_val(ref_bf16_bits(f)); }
// the value an IEEE half holds after a round-to-nearest-even conversion (subnormals below 2^-14, infinity past 65520)
inline float ref_round_fp16(float f) {
    if (f == 0.0f || std::isnan(f) || std::isinf(f)) return f;
    int e;
    (void)std::frexp(std::fabs(f), &e);                              // |f| = m * 2^e, m in [0.5, 1)
    const float ulp = std::ldexp(1.0f, std::max(e - 1, -14) - 10);   // 11 significant bits; fixed step when subnormal
    const float r = std::nearbyint(f / ulp) * ulp;                   // (a power-of-two scale: exact; ties to even)
    return std::fabs(r) > 65504.0f ? std::copysign(INFINITY, f) : r;
}

struct RefOpt {
    enum Round { EXACT = 0, BF16 = 1, FP16 = 2 };
    // softmax(s) v of one query: PLAIN in double; NORM_BF16 the normalized weights rounded to BF16 (a BF16 softmax);
    // FUSED as the engine's kernel: keys in tiles of 32, a running maximum, exp(s - max) rounded to fp16, float sums
    enum Attn { PLAIN = 0, NORM_BF16 = 1, FUSED = 2 };
    Round norm = EXACT;       // the rmsnorm outputs (operands of wqkv, w1 and the aligner)
    Round qkv = EXACT;        // wqkv's output + bias, and q / k after the rotation
    Round attn_out = EXACT;   // the attention's output (operand of wo)
    Round mlp = EXACT;        // gate, up, silu(gate) and their product (operand of w2)
    Round aligner = EXACT;    // the aligner's w1 output + bias and its GELU (operand of its w2)
    Attn attn = PLAIN;
    // true: rounded after every operation, as a model run in one 16-bit type does (the bias add, the rotation, the
    // SiLU and its product, the GELU); false: only what the next linear layer or the attention reads is rounded
    bool steps = true;
    bool float_sums = false;  // the linear layers' sums in float (another summation: shows the tower's sensitivity)
    int threads = 0;          // 0 = the machine's
    static RefOpt all(Round r, Attn a) {
        RefOpt o;
        o.norm = o.qkv = o.attn_out = o.mlp = o.aligner = r;
        o.attn = a;
        return o;
    }
    static RefOpt exact() { return RefOpt(); }
    static RefOpt bf16() { return all(BF16, NORM_BF16); }   // a BF16 model run step by step
    static RefOpt engine() {                                 // dsv4_vision.cu: fp16 where a layer reads, FP32 between
        RefOpt o = all(FP16, FUSED);
        o.steps = false;
        return o;
    }
};
// (fp16: saturated at the largest half, as the engine's vis_h)
inline float ref_round(RefOpt::Round r, float v) {
    if (r == RefOpt::BF16) return ref_round_bf16(v);
    if (r == RefOpt::FP16) return ref_round_fp16(v > 65504.0f ? 65504.0f : v < -65504.0f ? -65504.0f : v);
    return v;
}

// one query, one head: scores s[n] (already scaled), values v[k * stride + d] -> out[hd]
inline void ref_attn(RefOpt::Attn mode, const float* s, int n, const float* v, size_t stride, int hd, float* out) {
    if (mode == RefOpt::FUSED) {
        const int tile = 32;
        float m = -INFINITY, l = 0.0f;
        std::vector<float> acc((size_t)hd, 0.0f);
        for (int t0 = 0; t0 < n; t0 += tile) {
            const int te = std::min(n, t0 + tile);
            float mx = m;
            for (int k = t0; k < te; k++) mx = std::max(mx, s[k]);
            const float al = std::exp(m - mx);
            m = mx;
            float rs = 0.0f;
            for (int d = 0; d < hd; d++) acc[(size_t)d] *= al;
            for (int k = t0; k < te; k++) {
                const float p = std::exp(s[k] - m);
                rs += p;
                const float ph = ref_round_fp16(p);
                const float* vk = v + (size_t)k * stride;
                for (int d = 0; d < hd; d++) acc[(size_t)d] += ph * vk[d];
            }
            l = l * al + rs;
        }
        for (int d = 0; d < hd; d++) out[d] = acc[(size_t)d] / l;
        return;
    }
    float mx = -INFINITY;
    for (int k = 0; k < n; k++) mx = std::max(mx, s[k]);
    double sum = 0.0;
    for (int k = 0; k < n; k++) sum += std::exp((double)s[k] - (double)mx);
    std::vector<double> acc((size_t)hd, 0.0);
    for (int k = 0; k < n; k++) {
        double p = std::exp((double)s[k] - (double)mx) / sum;
        if (mode == RefOpt::NORM_BF16) p = (double)ref_round_bf16((float)p);
        const float* vk = v + (size_t)k * stride;
        for (int d = 0; d < hd; d++) acc[(size_t)d] += p * (double)vk[d];
    }
    for (int d = 0; d < hd; d++) out[d] = (float)acc[(size_t)d];
}

namespace ref_detail {
inline void pfor(int threads, int n, const std::function<void(int)>& f) {
    const int nt = std::max(1, std::min(threads, n));
    if (nt == 1) {
        for (int i = 0; i < n; i++) f(i);
        return;
    }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] {
            for (int i = t; i < n; i += nt) f(i);
        });
    for (auto& x : th) x.join();
}
// sum_k a[k] b[k] in 8 lanes (a fixed order on every compiler, and one a compiler vectorizes without being told that
// it may reorder a sum)
template <class T>
inline T dot(const float* a, const float* b, int n) {
    T acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k = 0;
    for (; k + 8 <= n; k += 8)
        for (int j = 0; j < 8; j++) acc[j] += (T)a[k + j] * (T)b[k + j];
    T s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; k < n; k++) s += (T)a[k] * (T)b[k];
    return s;
}
// y[r][o] = sum_k x[r][k] w[o][k]
inline void linear(const RefOpt& o, int threads, const std::vector<float>& w, int out, int in, const float* x, size_t ldx,
                   int rows, float* y, size_t ldy) {
    pfor(threads, rows, [&](int r) {
        const float* xr = x + (size_t)r * ldx;
        for (int j = 0; j < out; j++) {
            const float* wj = w.data() + (size_t)j * in;
            y[(size_t)r * ldy + j] = o.float_sums ? dot<float>(xr, wj, in) : (float)dot<double>(xr, wj, in);
        }
    });
}
}   // namespace ref_detail

// The rows of a picture's span, BF16 [span tokens][out]: the start row, per grid row its rows and the newline row,
// the end row (the engine's image_<k>.bf16 dump). rgb: width * height * 3 bytes. false + err: the picture or the
// container does not fit.
inline bool ref_encode(const VisionStore& st, int width, int height, const uint8_t* rgb, const RefOpt& o,
                       std::vector<uint16_t>& out, std::string& err) {
    using namespace ref_detail;
    const Geo g = st.geo();
    int n_h = 0, n_w = 0;
    err = grid_of(g, width, height, &n_h, &n_w);
    if (!err.empty()) return false;
    if (g.heads <= 0 || g.dim % g.heads != 0 || (g.dim / g.heads) % 4 != 0) {
        err = "the head width must be a multiple of 4";
        return false;
    }
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, H = g.heads, hd = D / H, O = g.out;
    const int gh = height / P, gw = width / P, N = gh * gw, L = n_h * n_w, pp = P * P, half = hd / 2, nf = hd / 4;
    const int nt = o.threads > 0 ? o.threads : (int)std::max(1u, std::thread::hardware_concurrency());
    bool ok = true;
    auto W = [&](const std::string& name, std::initializer_list<int64_t> shape) {
        std::string e;
        const uint16_t* p = st.get(name, shape, e);
        size_t ne = 1;
        for (int64_t d : shape) ne *= (size_t)d;
        std::vector<float> v(ne, 0.0f);
        if (p == nullptr) {
            if (ok) err = e;
            ok = false;
            return v;
        }
        for (size_t i = 0; i < ne; i++) v[i] = ref_bf16_val(p[i]);
        return v;
    };
    auto rms = [&](const std::vector<float>& x, const std::vector<float>& w, std::vector<float>& xn) {
        pfor(nt, N, [&](int r) {
            const float* xr = x.data() + (size_t)r * D;
            double ss = 0.0;
            for (int e = 0; e < D; e++) ss += (double)xr[e] * (double)xr[e];
            const float rs = (float)(1.0 / std::sqrt(ss / (double)D + (double)g.eps));
            for (int e = 0; e < D; e++) xn[(size_t)r * D + e] = ref_round(o.norm, w[(size_t)e] * (xr[e] * rs));
        });
    };
    // patches -> x [N][D]
    std::vector<float> x((size_t)N * D), xn((size_t)N * D);
    {
        std::vector<float> patch((size_t)N * 3 * pp);
        for (int i = 0; i < N; i++)
            for (int e = 0; e < 3 * pp; e++) {
                const int c = e / pp, r = e % pp, y = (i / gw) * P + r / P, xx = (i % gw) * P + r % P;
                const float u = (float)rgb[((size_t)y * width + xx) * 3 + c];
                patch[(size_t)i * 3 * pp + e] = ref_round_bf16(((u / 255.0f) - 0.5f) / 0.5f);   // (the model's input is BF16)
            }
        const std::vector<float> pw = W("vision.patch_embed.proj.weight", {D, 3 * pp}), pb = W("vision.patch_embed.proj.bias", {D});
        if (!ok) return false;
        linear(o, nt, pw, D, 3 * pp, patch.data(), (size_t)3 * pp, N, x.data(), (size_t)D);
        for (int r = 0; r < N; r++)
            for (int e = 0; e < D; e++) x[(size_t)r * D + e] += pb[(size_t)e];
    }
    std::vector<float> inv((size_t)nf);
    for (int i = 0; i < nf; i++) inv[(size_t)i] = 1.0f / std::pow(g.theta, (float)(2 * i) / (float)half);
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> y((size_t)N * std::max(3 * D, 2 * I)), Q((size_t)N * D), K((size_t)N * D), V((size_t)N * D), ao((size_t)N * D),
        mid((size_t)N * I), y2((size_t)N * D);
    for (int l = 0; l < g.layers; l++) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        const std::vector<float> n1 = W(B + "norm1.weight", {D}), n2 = W(B + "norm2.weight", {D});
        const std::vector<float> wqkv = W(B + "attn.wqkv.weight", {3 * D, D}), bqkv = W(B + "attn.wqkv.bias", {3 * D});
        const std::vector<float> wo = W(B + "attn.wo.weight", {D, D}), bo = W(B + "attn.wo.bias", {D});
        const std::vector<float> w1 = W(B + "mlp.w1.weight", {2 * I, D}), w2 = W(B + "mlp.w2.weight", {D, I});
        if (!ok) return false;
        rms(x, n1, xn);
        linear(o, nt, wqkv, 3 * D, D, xn.data(), (size_t)D, N, y.data(), (size_t)3 * D);
        pfor(nt, N, [&](int r) {   // q, k rotated by the patch's row and column; v
            const RefOpt::Round step = o.steps ? o.qkv : RefOpt::EXACT;
            const int row = r / gw, col = r % gw;
            const float* yr = y.data() + (size_t)r * 3 * D;
            for (int which = 0; which < 2; which++)
                for (int h = 0; h < H; h++)
                    for (int d = 0; d < half; d++) {
                        const int base = which * D + h * hd;
                        const float x1 = ref_round(step, yr[base + d] + bqkv[(size_t)(base + d)]);
                        const float x2 = ref_round(step, yr[base + d + half] + bqkv[(size_t)(base + d + half)]);
                        const float ang = (float)(d < nf ? row : col) * inv[(size_t)(d % nf)];
                        const float sn = std::sin(ang), cs = std::cos(ang);
                        float* dst = (which ? K : Q).data() + (size_t)r * D + h * hd;
                        dst[d] = ref_round(o.qkv, x1 * cs - x2 * sn);
                        dst[d + half] = ref_round(o.qkv, x2 * cs + x1 * sn);
                    }
            for (int e = 0; e < D; e++) V[(size_t)r * D + e] = ref_round(o.qkv, yr[2 * D + e] + bqkv[(size_t)(2 * D + e)]);
        });
        pfor(nt, N, [&](int q) {
            std::vector<float> s((size_t)N), oh((size_t)hd);
            for (int h = 0; h < H; h++) {
                const float* qv = Q.data() + (size_t)q * D + h * hd;
                for (int k = 0; k < N; k++) {
                    s[(size_t)k] = (float)dot<double>(qv, K.data() + (size_t)k * D + h * hd, hd) * scale;
                }
                ref_attn(o.attn, s.data(), N, V.data() + h * hd, (size_t)D, hd, oh.data());
                for (int d = 0; d < hd; d++) ao[(size_t)q * D + h * hd + d] = ref_round(o.attn_out, oh[(size_t)d]);
            }
        });
        linear(o, nt, wo, D, D, ao.data(), (size_t)D, N, y.data(), (size_t)D);
        for (int r = 0; r < N; r++)
            for (int e = 0; e < D; e++) x[(size_t)r * D + e] += y[(size_t)r * D + e] + bo[(size_t)e];
        rms(x, n2, xn);
        linear(o, nt, w1, 2 * I, D, xn.data(), (size_t)D, N, y.data(), (size_t)2 * I);
        pfor(nt, N, [&](int r) {
            for (int e = 0; e < I; e++) {
                const RefOpt::Round step = o.steps ? o.mlp : RefOpt::EXACT;
                const float gt = ref_round(step, y[(size_t)r * 2 * I + e]), up = ref_round(step, y[(size_t)r * 2 * I + I + e]);
                mid[(size_t)r * I + e] = ref_round(o.mlp, ref_round(step, gt / (1.0f + std::exp(-gt))) * up);
            }
        });
        linear(o, nt, w2, D, I, mid.data(), (size_t)I, N, y2.data(), (size_t)D);
        for (size_t i = 0; i < x.size(); i++) x[i] += y2[i];
    }
    // the last norm, the m x m unfold (zero past the grid), the aligner
    const int in1 = D * M * M;
    const std::vector<float> nw = W("vision.norm.weight", {D});
    const std::vector<float> a1 = W("aligner.w1.weight", {O, in1}), b1 = W("aligner.w1.bias", {O});
    const std::vector<float> a2 = W("aligner.w2.weight", {O, O}), b2 = W("aligner.w2.bias", {O});
    std::string e2;
    const uint16_t* ms = st.get("image_start", {O}, e2);
    const uint16_t* mn = st.get("image_newline", {O}, e2);
    const uint16_t* me = st.get("image_end", {O}, e2);
    if (ok && (ms == nullptr || mn == nullptr || me == nullptr)) {
        ok = false;
        err = e2;
    }
    if (!ok) return false;
    rms(x, nw, xn);
    std::vector<float> un((size_t)L * in1, 0.0f), ya((size_t)L * O), act((size_t)L * O), yb((size_t)L * O);
    for (int li = 0; li < L; li++)
        for (int f = 0; f < in1; f++) {
            const int c = f / (M * M), k = f % (M * M), yy = (li / n_w) * M + k / M, xx = (li % n_w) * M + k % M;
            un[(size_t)li * in1 + f] = yy < gh && xx < gw ? xn[((size_t)yy * gw + xx) * D + c] : 0.0f;
        }
    linear(o, nt, a1, O, in1, un.data(), (size_t)in1, L, ya.data(), (size_t)O);
    for (int r = 0; r < L; r++)
        for (int e = 0; e < O; e++) {
            const float v = ref_round(o.steps ? o.aligner : RefOpt::EXACT, ya[(size_t)r * O + e] + b1[(size_t)e]);
            act[(size_t)r * O + e] = ref_round(o.aligner, 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)));
        }
    linear(o, nt, a2, O, O, act.data(), (size_t)O, L, yb.data(), (size_t)O);
    out.clear();
    out.reserve((size_t)span_tokens(n_h, n_w) * O);
    out.insert(out.end(), ms, ms + O);
    for (int r = 0; r < n_h; r++) {
        for (int c = 0; c < n_w; c++)
            for (int e = 0; e < O; e++) out.push_back(ref_bf16_bits(yb[(size_t)(r * n_w + c) * O + e] + b2[(size_t)e]));
        out.insert(out.end(), mn, mn + O);
    }
    out.insert(out.end(), me, me + O);
    return true;
}

// ---------------------------------------------------------------- comparing two dumps
struct RowStats {
    int rows = 0, min_row = -1, below_999 = 0, below_99 = 0;
    double mean = 0.0, min = 2.0;
};
// per-row cosine of two BF16 row files of the same size ([rows][dim]); false: sizes differ or are no rows of dim.
// A row that is zero in both counts as equal (1), zero in one as 0.
inline bool row_cosines(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int dim, RowStats& st) {
    st = RowStats();
    if (dim <= 0 || a.empty() || a.size() != b.size() || a.size() % (size_t)dim != 0) return false;
    st.rows = (int)(a.size() / (size_t)dim);
    for (int r = 0; r < st.rows; r++) {
        double d = 0.0, x = 0.0, y = 0.0;
        for (int e = 0; e < dim; e++) {
            const double p = ref_bf16_val(a[(size_t)r * dim + e]), q = ref_bf16_val(b[(size_t)r * dim + e]);
            d += p * q;
            x += p * p;
            y += q * q;
        }
        const double c = x == 0.0 && y == 0.0 ? 1.0 : x == 0.0 || y == 0.0 ? 0.0 : d / std::sqrt(x * y);
        st.mean += c;
        if (c < st.min) {
            st.min = c;
            st.min_row = r;
        }
        st.below_999 += c < 0.999;
        st.below_99 += c < 0.99;
    }
    st.mean /= st.rows;
    return true;
}
// The tower check of a GPU build, per picture: its rows against the reference's (`mine`), with another engine's rows
// against the same reference as the yardstick (`other`): the mean must reach min_mean, and the worst row must not be
// more than `slack` below the other engine's worst row (single rows are sensitive in every implementation).
inline bool tower_gate(const RowStats& mine, const RowStats& other, std::string& why, double min_mean = 0.999, double slack = 0.005) {
    why.clear();
    if (mine.rows <= 0 || mine.rows != other.rows) why = "no rows, or the two comparisons differ in rows";
    else if (!(mine.mean >= min_mean)) why = "mean cosine " + std::to_string(mine.mean) + " below " + std::to_string(min_mean);
    else if (!(mine.min >= other.min - slack))
        why = "worst row " + std::to_string(mine.min_row) + " at " + std::to_string(mine.min) + ", the other engine's worst is " +
              std::to_string(other.min);
    return why.empty();
}

}   // namespace dsv4vis
