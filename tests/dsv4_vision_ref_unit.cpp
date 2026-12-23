// [dsv4-vision] CPU-only unit test of the vision tower's CPU reference (src/dsv4/dsv4_vision_ref.h), on a tiny tower
// written here: the reference against a second, naive implementation in this file (complex-number position code, plain
// loops, double), the span layout and marker rows, the same bits for any thread count, the rounding helpers, the three
// attention modes on cases that tell them apart, the rounding options (applied, and close to the exact rows on a
// well-conditioned tower), and the comparison / gate helpers the GPU checks use. No GPU, no model.
#include "dsv4/dsv4_vision_ref.h"

#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

using namespace dsv4vis;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

// a tower of 2 blocks: width 16, 2 heads of 8 (two frequencies for the row, two for the column), inter 6, patch 2,
// merge 2, LLM width 12; every tensor filled with small values a BF16 holds exactly
struct Tiny {
    int layers = 2, dim = 16, heads = 2, inter = 6, patch = 2, merge = 2, out = 12;
    std::vector<std::pair<std::string, std::vector<long>>> ts;
    std::map<std::string, std::vector<float>> val;
    uint32_t seed = 12345u;
    float rnd() {   // a multiple of 1/16 in [-1, 1]
        seed = seed * 1664525u + 1013904223u;
        return (float)((int)((seed >> 16) % 33u) - 16) / 16.0f;
    }
    void add(const std::string& name, std::vector<long> shape, float scale, float offset) {
        size_t ne = 1;
        for (long d : shape) ne *= (size_t)d;
        std::vector<float> v(ne);
        for (float& x : v) x = offset + scale * rnd();
        ts.push_back({name, shape});
        val[name] = v;
    }
    Tiny() {
        const long pp = (long)patch * patch;
        add("vision.patch_embed.proj.weight", {dim, 3 * pp}, 0.5f, 0.0f);
        add("vision.patch_embed.proj.bias", {dim}, 0.25f, 0.0f);
        for (int l = 0; l < layers; l++) {
            const std::string b = "vision.blocks." + std::to_string(l) + ".";
            add(b + "norm1.weight", {dim}, 0.25f, 1.0f);
            add(b + "norm2.weight", {dim}, 0.25f, 1.0f);
            add(b + "attn.wqkv.weight", {3L * dim, dim}, 1.0f, 0.0f);
            add(b + "attn.wqkv.bias", {3L * dim}, 0.5f, 0.0f);
            add(b + "attn.wo.weight", {dim, dim}, 0.5f, 0.0f);
            add(b + "attn.wo.bias", {dim}, 0.25f, 0.0f);
            add(b + "mlp.w1.weight", {2L * inter, dim}, 0.5f, 0.0f);
            add(b + "mlp.w2.weight", {dim, inter}, 0.5f, 0.0f);
        }
        add("vision.norm.weight", {dim}, 0.25f, 1.0f);
        add("aligner.w1.weight", {out, (long)dim * merge * merge}, 0.5f, 0.0f);
        add("aligner.w1.bias", {out}, 0.25f, 0.0f);
        add("aligner.w2.weight", {out, out}, 0.5f, 0.0f);
        add("aligner.w2.bias", {out}, 0.25f, 0.0f);
        add("image_start", {out}, 1.0f, 3.0f);
        add("image_newline", {out}, 1.0f, -3.0f);
        add("image_end", {out}, 1.0f, 5.0f);
    }
    void write(const std::string& dir) const {
        std::string j = "{\"from\": \"test\", \"config\": {\"vision.num_hidden_layers\": " + std::to_string(layers) +
                        ", \"vision.hidden_size\": " + std::to_string(dim) + ", \"vision.num_attention_heads\": " + std::to_string(heads) +
                        ", \"vision.intermediate_size\": " + std::to_string(inter) + ", \"vision.patch_size\": " + std::to_string(patch) +
                        ", \"vision.rope_theta\": 16, \"vision.downsample_ratio\": " + std::to_string(merge) +
                        ", \"vision.max_image_tokens\": 64, \"vision.min_pixels\": 16, \"image_token_id\": 77}, \"tensors\": [";
        std::vector<uint16_t> bin;
        for (size_t i = 0; i < ts.size(); i++) {
            const std::vector<float>& v = val.at(ts[i].first);
            std::string sh;
            for (size_t k = 0; k < ts[i].second.size(); k++) sh += (k ? ", " : "") + std::to_string(ts[i].second[k]);
            j += std::string(i ? ", " : "") + "[\"" + ts[i].first + "\", \"BF16\", " + std::to_string(bin.size() * 2) + ", " +
                 std::to_string(v.size() * 2) + ", [" + sh + "]]";
            for (float x : v) {
                EXPECT(ref_bf16_val(ref_bf16_bits(x)) == x);   // the test's values are exact in BF16
                bin.push_back(ref_bf16_bits(x));
            }
        }
        j += "]}";
        std::ofstream(dir + "/vision.json") << j;
        std::ofstream b(dir + "/vision.bin", std::ios::binary);
        b.write((const char*)bin.data(), (std::streamsize)(bin.size() * 2));
    }
};

static std::string tmpdir() {
    char t[] = "./dsv4_vision_ref_XXXXXX";
    const char* d = mkdtemp(t);
    if (!d) { perror("mkdtemp"); exit(2); }
    return d;
}

// ---------------------------------------------------------------- the naive second implementation (double)
using Vec = std::vector<double>;
static Vec lin(const std::vector<float>& w, int out, int in, const Vec& x) {   // one row
    Vec y((size_t)out, 0.0);
    for (int o = 0; o < out; o++)
        for (int k = 0; k < in; k++) y[(size_t)o] += (double)w[(size_t)o * in + k] * x[(size_t)k];
    return y;
}
static Vec rmsn(const std::vector<float>& w, const Vec& x) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double rs = 1.0 / std::sqrt(ss / (double)x.size() + 1e-6);
    Vec y(x.size());
    for (size_t e = 0; e < x.size(); e++) y[e] = (double)w[e] * x[e] * rs;
    return y;
}
// the aligner rows [n_h * n_w][out] of a width x height picture, nothing rounded but the model's BF16 input
static std::vector<Vec> naive(const Tiny& m, int width, int height, const std::vector<uint8_t>& rgb) {
    const int P = m.patch, gh = height / P, gw = width / P, N = gh * gw, D = m.dim, hd = D / m.heads, half = hd / 2, nf = hd / 4;
    std::vector<Vec> x((size_t)N);
    for (int i = 0; i < N; i++) {
        Vec patch;
        for (int c = 0; c < 3; c++)
            for (int dy = 0; dy < P; dy++)
                for (int dx = 0; dx < P; dx++) {
                    const float u = (float)rgb[((size_t)((i / gw) * P + dy) * width + (size_t)((i % gw) * P + dx)) * 3 + c];
                    patch.push_back((double)ref_round_bf16((u / 255.0f - 0.5f) / 0.5f));
                }
        x[(size_t)i] = lin(m.val.at("vision.patch_embed.proj.weight"), D, 3 * P * P, patch);
        for (int e = 0; e < D; e++) x[(size_t)i][(size_t)e] += (double)m.val.at("vision.patch_embed.proj.bias")[(size_t)e];
    }
    for (int l = 0; l < m.layers; l++) {
        const std::string b = "vision.blocks." + std::to_string(l) + ".";
        std::vector<Vec> qkv((size_t)N);
        for (int i = 0; i < N; i++) {
            qkv[(size_t)i] = lin(m.val.at(b + "attn.wqkv.weight"), 3 * D, D, rmsn(m.val.at(b + "norm1.weight"), x[(size_t)i]));
            for (int e = 0; e < 3 * D; e++) qkv[(size_t)i][(size_t)e] += (double)m.val.at(b + "attn.wqkv.bias")[(size_t)e];
        }
        // a head's dimension d pairs with d + half as one complex number, turned by the patch's row (d < nf) or column
        auto turned = [&](int i, int which, int h, int d) {
            const double ang = (double)(d < nf ? i / gw : i % gw) * std::pow(16.0, -(double)(2 * (d % nf)) / (double)half);
            const std::complex<double> z(qkv[(size_t)i][(size_t)(which * D + h * hd + d)], qkv[(size_t)i][(size_t)(which * D + h * hd + d + half)]);
            return z * std::polar(1.0, ang);
        };
        std::vector<Vec> att((size_t)N, Vec((size_t)D, 0.0));
        for (int h = 0; h < m.heads; h++)
            for (int i = 0; i < N; i++) {
                Vec s((size_t)N, 0.0);
                double mx = -1e300, sum = 0.0;
                for (int k = 0; k < N; k++) {
                    for (int d = 0; d < half; d++) s[(size_t)k] += (turned(i, 0, h, d) * std::conj(turned(k, 1, h, d))).real();
                    s[(size_t)k] /= std::sqrt((double)hd);
                    mx = std::max(mx, s[(size_t)k]);
                }
                for (int k = 0; k < N; k++) sum += std::exp(s[(size_t)k] - mx);
                for (int k = 0; k < N; k++)
                    for (int d = 0; d < hd; d++)
                        att[(size_t)i][(size_t)(h * hd + d)] += std::exp(s[(size_t)k] - mx) / sum * qkv[(size_t)k][(size_t)(2 * D + h * hd + d)];
            }
        for (int i = 0; i < N; i++) {
            const Vec o = lin(m.val.at(b + "attn.wo.weight"), D, D, att[(size_t)i]);
            for (int e = 0; e < D; e++) x[(size_t)i][(size_t)e] += o[(size_t)e] + (double)m.val.at(b + "attn.wo.bias")[(size_t)e];
            const Vec y = lin(m.val.at(b + "mlp.w1.weight"), 2 * m.inter, D, rmsn(m.val.at(b + "norm2.weight"), x[(size_t)i]));
            Vec mid((size_t)m.inter);
            for (int e = 0; e < m.inter; e++) mid[(size_t)e] = y[(size_t)e] / (1.0 + std::exp(-y[(size_t)e])) * y[(size_t)(m.inter + e)];
            const Vec y2 = lin(m.val.at(b + "mlp.w2.weight"), D, m.inter, mid);
            for (int e = 0; e < D; e++) x[(size_t)i][(size_t)e] += y2[(size_t)e];
        }
    }
    const int M = m.merge, n_h = (gh + M - 1) / M, n_w = (gw + M - 1) / M;
    std::vector<Vec> out;
    for (int bi = 0; bi < n_h; bi++)
        for (int bj = 0; bj < n_w; bj++) {
            Vec un((size_t)D * M * M, 0.0);
            for (int kh = 0; kh < M; kh++)
                for (int kw = 0; kw < M; kw++) {
                    const int y = bi * M + kh, xx = bj * M + kw;
                    if (y >= gh || xx >= gw) continue;   // zero past the grid
                    const Vec xn = rmsn(m.val.at("vision.norm.weight"), x[(size_t)(y * gw + xx)]);
                    for (int c = 0; c < D; c++) un[(size_t)(c * M * M + kh * M + kw)] = xn[(size_t)c];
                }
            Vec a = lin(m.val.at("aligner.w1.weight"), m.out, D * M * M, un);
            for (int e = 0; e < m.out; e++) {
                const double v = a[(size_t)e] + (double)m.val.at("aligner.w1.bias")[(size_t)e];
                a[(size_t)e] = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
            }
            Vec r = lin(m.val.at("aligner.w2.weight"), m.out, m.out, a);
            for (int e = 0; e < m.out; e++) r[(size_t)e] += (double)m.val.at("aligner.w2.bias")[(size_t)e];
            out.push_back(r);
        }
    return out;
}

static void test_rounding() {
    EXPECT(ref_round_bf16(1.0f) == 1.0f && ref_round_bf16(-0.375f) == -0.375f);
    EXPECT(ref_round_bf16(1.0f + 1.0f / 256) == 1.0f);                         // a tie: to the even mantissa
    EXPECT(ref_round_bf16(1.0f + 3.0f / 256) == 1.0f + 1.0f / 64);
    EXPECT(ref_round_bf16(1.0f + 1.1f / 256) == 1.0f + 1.0f / 128);
    EXPECT(ref_round_fp16(1.0f) == 1.0f && ref_round_fp16(-0.375f) == -0.375f && ref_round_fp16(0.0f) == 0.0f);
    EXPECT(ref_round_fp16(1.0f + 1.0f / 2048) == 1.0f);                        // a tie
    EXPECT(ref_round_fp16(1.0f + 3.0f / 2048) == 1.0f + 1.0f / 512);
    EXPECT(ref_round_fp16(1.0f + 1.0f / 256) == 1.0f + 1.0f / 256);            // BF16 drops it, a half keeps it
    EXPECT(ref_round_fp16(0.1f) != 0.1f && std::fabs(ref_round_fp16(0.1f) - 0.1f) < 0.1f / 2048);
    const float sub = std::ldexp(1.0f, -24);                                   // the smallest half
    EXPECT(ref_round_fp16(3.1e-8f) == sub && ref_round_fp16(2.9e-8f) == 0.0f && ref_round_fp16(-3.1e-8f) == -sub);
    EXPECT(ref_round_fp16(std::ldexp(1.0f, -25)) == 0.0f);                     // a tie at half the smallest: to zero
    EXPECT(ref_round_fp16(std::ldexp(1.0f, -14)) == std::ldexp(1.0f, -14));    // the smallest normal
    EXPECT(ref_round_fp16(65504.0f) == 65504.0f && ref_round_fp16(65519.0f) == 65504.0f);
    EXPECT(std::isinf(ref_round_fp16(65520.0f)) && std::isinf(ref_round_fp16(-70000.0f)) && ref_round_fp16(-70000.0f) < 0);
    EXPECT(ref_round(RefOpt::EXACT, 0.1f) == 0.1f && ref_round(RefOpt::BF16, 0.1f) == ref_round_bf16(0.1f) &&
           ref_round(RefOpt::FP16, 0.1f) == ref_round_fp16(0.1f) && ref_round_bf16(0.1f) != ref_round_fp16(0.1f));
    // a value a layer reads is saturated at the largest half, not turned into infinity
    EXPECT(ref_round(RefOpt::FP16, 1.0e6f) == 65504.0f && ref_round(RefOpt::FP16, -1.0e6f) == -65504.0f && ref_round(RefOpt::BF16, 1.0e6f) > 9.0e5f);
}

static void test_attention() {
    {   // equal scores: the mean of the values. A BF16 softmax's weights do not sum to 1 (3 x bf16(1/3))
        const float s[3] = {0.5f, 0.5f, 0.5f}, v[6] = {3.0f, 10.0f, 6.0f, 20.0f, 9.0f, 30.0f};
        float o[2];
        ref_attn(RefOpt::PLAIN, s, 3, v, 2, 2, o);
        EXPECT(std::fabs(o[0] - 6.0f) < 1e-5f && std::fabs(o[1] - 20.0f) < 1e-5f);
        ref_attn(RefOpt::FUSED, s, 3, v, 2, 2, o);
        EXPECT(std::fabs(o[0] - 6.0f) < 1e-5f && std::fabs(o[1] - 20.0f) < 1e-5f);
        ref_attn(RefOpt::NORM_BF16, s, 3, v, 2, 2, o);
        const float third = ref_round_bf16(1.0f / 3.0f);
        EXPECT(third != 1.0f / 3.0f && std::fabs(o[0] - 18.0f * third) < 1e-5f && std::fabs(o[0] - 6.0f) > 1e-3f);
    }
    {   // a weight below the smallest half is dropped by the fused kernel's fp16 step, kept by the others
        const float s[2] = {0.0f, -20.0f}, v[2] = {1.0f, 1.0e6f};
        float p, f, b;
        ref_attn(RefOpt::PLAIN, s, 2, v, 1, 1, &p);
        ref_attn(RefOpt::FUSED, s, 2, v, 1, 1, &f);
        ref_attn(RefOpt::NORM_BF16, s, 2, v, 1, 1, &b);
        EXPECT(std::fabs(p - 1.0020612f) < 1e-5f && std::fabs(f - 1.0f) < 1e-6f && std::fabs(b - p) < 1e-4f);
    }
    for (int up = 0; up < 2; up++) {   // more keys than a tile, the maximum in the last tile (the sum is rescaled) or the first
        const int n = 100;
        std::vector<float> s((size_t)n), v((size_t)n);
        for (int k = 0; k < n; k++) {
            s[(size_t)k] = 0.5f * (float)(up ? k : n - 1 - k);
            v[(size_t)k] = (float)k - 7.0f;
        }
        float p, f;
        ref_attn(RefOpt::PLAIN, s.data(), n, v.data(), 1, 1, &p);
        ref_attn(RefOpt::FUSED, s.data(), n, v.data(), 1, 1, &f);
        EXPECT(std::fabs(p) > 1.0f && std::fabs(f - p) < 2e-3f * std::fabs(p));
    }
    {   // the stride: values of other heads between the rows are not read
        const float s[2] = {1.0f, 1.0f}, v[8] = {2.0f, 99.0f, 99.0f, 99.0f, 4.0f, 99.0f, 99.0f, 99.0f};
        float o;
        ref_attn(RefOpt::PLAIN, s, 2, v, 4, 1, &o);
        EXPECT(std::fabs(o - 3.0f) < 1e-6f);
    }
}

static void test_tower() {
    const std::string d = tmpdir();
    Tiny m;
    m.write(d);
    VisionStore st;
    std::string err;
    EXPECT(st.open(d, err));
    if (!err.empty()) fprintf(stderr, "%s\n", err.c_str());
    const int w = 8, h = 6, O = m.out;   // 4 x 3 patches -> 2 x 2 aligner rows (the last patch row padded with zeros)
    std::vector<uint8_t> rgb((size_t)w * h * 3);
    for (size_t i = 0; i < rgb.size(); i++) rgb[i] = (uint8_t)((i * 37 + 11) % 256);
    std::vector<uint16_t> ex;
    RefOpt one = RefOpt::exact();
    one.threads = 1;
    EXPECT(ref_encode(st, w, h, rgb.data(), one, ex, err) && err.empty());
    // the span: start, 2 rows + newline, 2 rows + newline, end
    EXPECT(ex.size() == (size_t)span_tokens(2, 2) * O);
    if (ex.size() == (size_t)8 * O) {
        auto marker = [&](int row, const char* name) {
            bool same = true;
            for (int e = 0; e < O; e++) same &= ref_bf16_val(ex[(size_t)row * O + e]) == m.val.at(name)[(size_t)e];
            return same;
        };
        EXPECT(marker(0, "image_start") && marker(3, "image_newline") && marker(6, "image_newline") && marker(7, "image_end"));
        EXPECT(!marker(1, "image_newline") && !marker(2, "image_start"));
        // against the naive implementation: equal up to the output's BF16 step
        const std::vector<Vec> nv = naive(m, w, h, rgb);
        EXPECT(nv.size() == 4);
        const int at[4] = {1, 2, 4, 5};
        double worst = 0.0, big = 0.0;
        for (int r = 0; r < 4 && nv.size() == 4; r++)
            for (int e = 0; e < O; e++) {
                const double got = ref_bf16_val(ex[(size_t)at[r] * O + e]), want = nv[(size_t)r][(size_t)e];
                worst = std::max(worst, std::fabs(got - want) / (std::fabs(want) + 1e-3));
                big = std::max(big, std::fabs(want));
            }
        EXPECT(worst < 1.0 / 200 && big > 0.25);   // (half a BF16 step is 1 / 512 of the value)
        if (worst >= 1.0 / 200) fprintf(stderr, "worst relative difference to the naive tower: %g\n", worst);
    }
    // the same bits for any thread count
    std::vector<uint16_t> ex3;
    RefOpt three = RefOpt::exact();
    three.threads = 3;
    EXPECT(ref_encode(st, w, h, rgb.data(), three, ex3, err) && ex3 == ex);
    // the rounding options: applied (other bits than the exact rows) and close on this well-conditioned tower
    auto run = [&](RefOpt o) {
        std::vector<uint16_t> r;
        o.threads = 2;
        EXPECT(ref_encode(st, w, h, rgb.data(), o, r, err));
        RowStats s;
        EXPECT(row_cosines(r, ex, O, s));
        EXPECT(s.rows == 8 && s.min > 0.999);
        return r;
    };
    const std::vector<uint16_t> eng = run(RefOpt::engine()), b16 = run(RefOpt::bf16()), h16 = run(RefOpt::all(RefOpt::FP16, RefOpt::PLAIN));
    EXPECT(eng != ex && b16 != ex && eng != b16 && h16 != b16);
    // the presets: the GPU tower keeps fp16 where a layer reads and FP32 between; a BF16 model rounds every step
    const RefOpt en = RefOpt::engine(), bm = RefOpt::bf16();
    EXPECT(en.attn == RefOpt::FUSED && en.norm == RefOpt::FP16 && en.qkv == RefOpt::FP16 && en.attn_out == RefOpt::FP16 &&
           en.mlp == RefOpt::FP16 && en.aligner == RefOpt::FP16 && !en.steps);
    EXPECT(bm.attn == RefOpt::NORM_BF16 && bm.norm == RefOpt::BF16 && bm.mlp == RefOpt::BF16 && bm.steps);
    EXPECT(RefOpt::exact().qkv == RefOpt::EXACT && RefOpt::exact().attn == RefOpt::PLAIN && !RefOpt::exact().float_sums);
    for (int place = 1; place < 5; place++) {   // rounding every step is another result than rounding what a layer reads
        if (place == 2) continue;               // (the attention's output is one value: no steps)
        RefOpt a = RefOpt::exact(), b;
        (place == 1 ? a.qkv : place == 3 ? a.mlp : a.aligner) = RefOpt::BF16;
        b = a;
        b.steps = false;
        const std::vector<uint16_t> ra = run(a), rb = run(b);
        EXPECT(ra != rb && rb != ex);
    }
    {   // the engine's rows are closer to the exact ones than a BF16 model's
        RowStats se, sb;
        EXPECT(row_cosines(eng, ex, O, se) && row_cosines(b16, ex, O, sb) && 1.0 - se.mean < (1.0 - sb.mean) / 4);
    }
    for (int place = 0; place < 5; place++) {   // each place alone changes the rows
        RefOpt o = RefOpt::exact();
        (place == 0 ? o.norm : place == 1 ? o.qkv : place == 2 ? o.attn_out : place == 3 ? o.mlp : o.aligner) = RefOpt::BF16;
        EXPECT(run(o) != ex);
    }
    RefOpt fs = RefOpt::exact();
    fs.float_sums = true;
    (void)run(fs);   // (another summation: close)
    {   // ... and really another one: a sum a float loses and a double keeps
        const std::vector<float> wsum = {1.0f, 1.0f, 1.0f};
        const float xs[3] = {1.0e8f, 1.0f, -1.0e8f};
        float yd = -1.0f, yf = -1.0f;
        ref_detail::linear(RefOpt::exact(), 1, wsum, 1, 3, xs, 3, 1, &yd, 1);
        ref_detail::linear(fs, 1, wsum, 1, 3, xs, 3, 1, &yf, 1);
        EXPECT(yd == 1.0f && yf == 0.0f);
        std::vector<float> a17(17), b17(17);   // the 8 lanes and the tail: 1 * 1 + 2 * 2 + ... + 17 * 17
        for (int i = 0; i < 17; i++) a17[(size_t)i] = b17[(size_t)i] = (float)(i + 1);
        EXPECT(ref_detail::dot<double>(a17.data(), b17.data(), 17) == 1785.0 && ref_detail::dot<float>(a17.data(), b17.data(), 16) == 1496.0f);
    }
    // a picture the geometry refuses
    std::vector<uint16_t> none;
    EXPECT(!ref_encode(st, 7, 6, rgb.data(), one, none, err) && !err.empty());
    st.close();
    unlink((d + "/vision.json").c_str());
    unlink((d + "/vision.bin").c_str());
    rmdir(d.c_str());
}

static void test_compare() {
    const int dim = 4;
    auto rows = [&](std::initializer_list<float> v) {
        std::vector<uint16_t> r;
        for (float x : v) r.push_back(ref_bf16_bits(x));
        return r;
    };
    // same direction, orthogonal, 45 degrees, both zero, a little off (cosine 0.99504)
    const std::vector<uint16_t> a = rows({1, 0, 0, 0, 0, 2, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0});
    const std::vector<uint16_t> b = rows({3, 0, 0, 0, 0, 0, 5, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0.125f, 0, 0});
    RowStats s;
    EXPECT(row_cosines(a, b, dim, s));
    EXPECT(s.rows == 5 && s.min_row == 1 && std::fabs(s.min) < 1e-12 && s.below_999 == 3 && s.below_99 == 2);
    EXPECT(std::fabs(s.mean - (1.0 + 0.0 + std::sqrt(0.5) + 1.0 + 1.0 / std::sqrt(1.015625)) / 5) < 1e-9);
    EXPECT(!row_cosines(a, rows({1, 0, 0, 0}), dim, s) && !row_cosines(a, b, 3, s) && !row_cosines(a, b, 0, s) && !row_cosines({}, {}, dim, s));
    // the gate: the mean, and the worst row against the other engine's worst row
    RowStats mine, other;
    std::string why;
    mine.rows = other.rows = 100;
    mine.mean = 0.9995;
    mine.min = 0.90;
    mine.min_row = 7;
    other.min = 0.904;
    EXPECT(tower_gate(mine, other, why) && why.empty());
    other.min = 0.906;
    EXPECT(!tower_gate(mine, other, why) && why.find("row 7") != std::string::npos);
    EXPECT(tower_gate(mine, other, why, 0.999, 0.01));
    other.min = 0.5;
    mine.mean = 0.9989;
    EXPECT(!tower_gate(mine, other, why) && why.find("mean") != std::string::npos);
    EXPECT(tower_gate(mine, other, why, 0.998));
    mine.mean = 0.9995;
    other.rows = 99;
    EXPECT(!tower_gate(mine, other, why));
    mine.rows = other.rows = 0;
    EXPECT(!tower_gate(mine, other, why));
    mine.rows = other.rows = 100;
    mine.mean = std::nan("");
    EXPECT(!tower_gate(mine, other, why));
}

int main() {
    test_rounding();
    test_attention();
    test_tower();
    test_compare();
    if (fails) {
        fprintf(stderr, "%d failure(s)\n", fails);
        return 1;
    }
    printf("dsv4_vision_ref_unit: ok\n");
    return 0;
}
