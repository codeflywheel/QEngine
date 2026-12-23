// [dsv4-vision] CPU-only unit test of the DSV4 image input's host rules (src/dsv4/dsv4_vision_plan.h): the aligner grid
// and span of a picture, the row kinds of a span, the image rows of a prefill chunk (the routing bias plan and the Engram
// mask), the Engram n-gram cut, the token id guards, the picture fingerprints and reuse keys, the encoder-output cache.
// No GPU, no model.
#include "dsv4/dsv4_vision_plan.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace dsv4vis;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static Geo geo1214() {   // DeepSeek-V4.1-Flash-1214's vision.json config
    Geo g;
    g.layers = 32, g.dim = 1024, g.heads = 16, g.inter = 2816, g.patch = 14, g.merge = 3, g.out = 5120;
    g.max_tokens = 1024, g.min_pixels = 295936, g.image_token = 129264;
    return g;
}

// ---- the reference router on the host (dsv4_kernels.cuh k_route without the cache-aware part): top-6 of
// sqrt(softplus(logit)) + bias, ties to the lower id
static void route6(const float* logits, const float* bias, int ne, int* ids) {
    std::vector<float> cv(ne);
    for (int e = 0; e < ne; e++) {
        const float l = logits[e], sp = l > 20.f ? l : log1pf(expf(l));
        cv[e] = sqrtf(sp) + bias[e];
    }
    for (int k = 0; k < 6; k++) {
        int be = 0;
        for (int e = 1; e < ne; e++)
            if (cv[e] > cv[be]) be = e;
        ids[k] = be;
        cv[be] = -INFINITY;
    }
}

static void test_grid() {
    const Geo g = geo1214();
    // (best_width, best_height) of DeepSeek's plan_image_grid -> (n_h, n_w): the cases of Maya's serve/test_ds4_vision.py
    const int c[][4] = {{812, 602, 15, 20},  {546, 546, 13, 13},   {1512, 1134, 27, 36}, {5012, 112, 3, 120},
                        {112, 5012, 120, 3}, {1708, 966, 23, 41},  {1036, 714, 17, 25},  {20006, 42, 1, 477}};
    for (auto& k : c) {
        int nh = 0, nw = 0;
        EXPECT(grid_of(g, k[0], k[1], &nh, &nw).empty());
        EXPECT(nh == k[2] && nw == k[3]);
        EXPECT(span_tokens(nh, nw) <= g.max_tokens);
    }
    EXPECT(span_tokens(15, 20) == 15 * 21 + 2);
    EXPECT(span_tokens(1, 1) == 4);
    int nh = 0, nw = 0;
    EXPECT(!grid_of(g, 0, 602, &nh, &nw).empty());        // no pixels
    EXPECT(!grid_of(g, 812, -14, &nh, &nw).empty());
    EXPECT(!grid_of(g, 813, 602, &nh, &nw).empty());      // not a multiple of the patch
    EXPECT(!grid_of(g, 812, 600, &nh, &nw).empty());
    EXPECT(!grid_of(g, 1680, 1680, &nh, &nw).empty());    // 40 x 41 + 2 = 1642 tokens: over the limit
    EXPECT(grid_of(g, 1302, 1302, &nh, &nw).empty() && nh == 31 && nw == 31);   // 31 x 32 + 2 = 994
    // the largest picture the tower's buffers must hold: the aligner cells within max_tokens, times merge^2 patches
    EXPECT(max_cells(g) == 1021);            // one row of 1021 cells: 1 x 1022 + 2
    EXPECT(max_patches(g) == 1021 * 9);
    Geo bad = g;
    bad.patch = 0;
    EXPECT(!grid_of(bad, 812, 602, &nh, &nw).empty());    // a config without a patch size never divides
}

static void test_rows() {
    // span at 5: n_h 2, n_w 3 -> START, 3 rows, NEWLINE, 3 rows, NEWLINE, END = 2 * 4 + 2 = 10 tokens
    std::vector<Span> sp = {{5, 2, 3}, {40, 1, 1}};
    EXPECT(sp[0].total() == 10 && sp[0].end() == 15 && sp[1].total() == 4);
    EXPECT(span_at(sp, 4) == -1 && span_at(sp, 5) == 0 && span_at(sp, 14) == 0 && span_at(sp, 15) == -1);
    EXPECT(span_at(sp, 39) == -1 && span_at(sp, 40) == 1 && span_at(sp, 43) == 1 && span_at(sp, 44) == -1);
    EXPECT(span_at({}, 5) == -1);
    const int want[10] = {ROW_START, 0, 1, 2, ROW_NEWLINE, 3, 4, 5, ROW_NEWLINE, ROW_END};
    for (int i = 0; i < 10; i++) EXPECT(row_kind(sp[0], 5 + i) == want[i]);
    EXPECT(row_kind(sp[0], 4) == ROW_TEXT && row_kind(sp[0], 15) == ROW_TEXT);
    EXPECT(row_kind(sp[1], 40) == ROW_START && row_kind(sp[1], 41) == 0 && row_kind(sp[1], 42) == ROW_NEWLINE &&
           row_kind(sp[1], 43) == ROW_END);
    // appending: ascending, never overlapping
    EXPECT(span_fits(sp, {44, 1, 1}) && !span_fits(sp, {43, 1, 1}) && !span_fits(sp, {0, 1, 1}));
    EXPECT(span_fits({}, {0, 1, 1}) && !span_fits({}, {-1, 1, 1}) && !span_fits({}, {0, 0, 1}));
}

static void test_ranges() {
    std::vector<Span> sp = {{5, 2, 3}, {40, 1, 1}};
    std::vector<std::pair<int, int>> r;
    image_ranges(sp, 0, 100, r);   // the whole prompt in one chunk
    EXPECT(r.size() == 2 && r[0] == std::make_pair(5, 10) && r[1] == std::make_pair(40, 4));
    image_ranges(sp, 8, 4, r);     // a chunk inside the first span
    EXPECT(r.size() == 1 && r[0] == std::make_pair(0, 4));
    image_ranges(sp, 12, 30, r);   // from inside the first span into the second
    EXPECT(r.size() == 2 && r[0] == std::make_pair(0, 3) && r[1] == std::make_pair(28, 2));
    image_ranges(sp, 15, 25, r);   // the text between them
    EXPECT(r.empty());
    image_ranges(sp, 44, 8, r);
    EXPECT(r.empty());
    image_ranges({}, 0, 100, r);
    EXPECT(r.empty());
    uint8_t m[100];
    EXPECT(image_mask(sp, 0, 100, m));
    for (int i = 0; i < 100; i++) EXPECT(m[i] == ((i >= 5 && i < 15) || (i >= 40 && i < 44) ? 1 : 0));
    EXPECT(!image_mask(sp, 15, 25, m));
    for (int i = 0; i < 25; i++) EXPECT(m[i] == 0);
    EXPECT(!image_mask({}, 0, 100, m));
    // a pass of a few rows (the decode path: one routing bias per pass) is all image rows or all text rows
    bool vl = true;
    EXPECT(small_pass(sp, 0, 8, &vl) == 5 && !vl);     // text up to the span's start at 5
    EXPECT(small_pass(sp, 5, 8, &vl) == 8 && vl);      // image rows 5 .. 12
    EXPECT(small_pass(sp, 13, 8, &vl) == 2 && vl);     // ... 13, 14: the span's end
    EXPECT(small_pass(sp, 15, 8, &vl) == 8 && !vl);    // text
    EXPECT(small_pass(sp, 36, 8, &vl) == 4 && !vl);    // text up to the second span at 40
    EXPECT(small_pass(sp, 42, 8, &vl) == 2 && vl);
    EXPECT(small_pass(sp, 44, 3, &vl) == 3 && !vl);    // text after the last span
    EXPECT(small_pass(sp, 4, 1, &vl) == 1 && !vl && small_pass(sp, 5, 1, &vl) == 1 && vl);
    EXPECT(small_pass({}, 7, 8, &vl) == 8 && !vl);
    {   // walking a prompt in passes of 8 covers every position once, each pass of one kind
        int pos = 0, npass = 0;
        while (pos < 60) {
            const int k = small_pass(sp, pos, std::min(8, 60 - pos), &vl);
            EXPECT(k >= 1);
            for (int i = pos; i < pos + k; i++) EXPECT((span_at(sp, i) >= 0) == vl);
            pos += k;
            npass++;
        }
        EXPECT(pos == 60 && npass == 10);   // 5 | 8 + 2 | 8 8 8 1 | 4 | 8 8
    }
    // the prefill's rule (what prefill() calls): a chunk above maxr rows is not cut, a pass of <= maxr rows is, and a
    // text sequence never is
    vl = true;
    EXPECT(prefill_pass(sp, 0, 100, 8, &vl) == 100 && !vl);
    EXPECT(prefill_pass(sp, 0, 9, 8, &vl) == 9 && !vl);
    EXPECT(prefill_pass(sp, 0, 8, 8, &vl) == 5 && !vl);
    EXPECT(prefill_pass(sp, 5, 8, 8, &vl) == 8 && vl);
    EXPECT(prefill_pass(sp, 13, 6, 8, &vl) == 2 && vl);
    EXPECT(prefill_pass(sp, 13, 100, 8, &vl) == 100 && !vl);
    vl = true;
    EXPECT(prefill_pass({}, 5, 8, 8, &vl) == 8 && !vl);
}

// Image rows are routed with the image bias, text rows with the text bias: the launches the engine issues for a chunk
// (route_launches: what dsv4.cu's route_rows runs), applied in order, leave every image row with the image bias's picks
// and every text row with the text bias's. The biases have the shape of the 1214 checkpoint's layer 0 (text 9.59 ..
// 9.88, image 20.54 .. 21.41; the first values are the checkpoint's): with the text bias on every row, each image row
// would pick other experts.
static void test_bias_plan() {
    const int NE = 384, n = 64;
    const float t0[12] = {9.8443f, 9.8524f, 9.8604f, 9.8223f, 9.7423f, 9.8483f, 9.8524f, 9.8443f, 9.8724f, 9.8483f, 9.8423f, 9.8483f};
    const float v0[12] = {21.2539f, 21.2719f, 21.2420f, 21.3739f, 21.3339f, 21.2400f, 21.2779f, 21.2619f, 20.9371f, 20.7722f, 21.2480f, 21.2360f};
    std::vector<float> bt(NE), bv(NE), lg((size_t)n * NE);
    uint32_t s = 12345;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return (float)(s >> 8) / (float)(1 << 24); };
    for (int e = 0; e < NE; e++) {
        bt[e] = e < 12 ? t0[e] : 9.592f + 0.292f * rnd();
        bv[e] = e < 12 ? v0[e] : 20.544f + 0.866f * rnd();
    }
    for (auto& x : lg) x = -4.f + 8.f * rnd();
    std::vector<Span> sp = {{10, 3, 4}};   // 3 * 5 + 2 = 17 tokens: positions 10 .. 26
    // a chunk at position 4 holding rows 4 .. 67: the plan the engine launches (text bias on every row, then the image
    // bias again on each image range)
    const int s0 = 4;
    std::vector<RouteLaunch> ln;
    route_launches(sp, s0, n, true, ln);
    EXPECT(ln.size() == 2 && ln[0].r0 == 0 && ln[0].nr == n && !ln[0].vl && ln[1].r0 == 6 && ln[1].nr == 17 && ln[1].vl);
    std::vector<int> got((size_t)n * 6, -1), text((size_t)n * 6), img((size_t)n * 6);
    for (int i = 0; i < n; i++) {
        route6(&lg[(size_t)i * NE], bt.data(), NE, &text[(size_t)i * 6]);
        route6(&lg[(size_t)i * NE], bv.data(), NE, &img[(size_t)i * 6]);
    }
    for (const RouteLaunch& L : ln)   // as the engine: one router launch per entry, in order, later ones overwrite
        for (int i = L.r0; i < L.r0 + L.nr; i++)
            route6(&lg[(size_t)i * NE], pick_bias(L.vl, bt.data(), bv.data()), NE, &got[(size_t)i * 6]);
    int differ = 0;
    for (int i = 0; i < n; i++) {
        const bool in = s0 + i >= 10 && s0 + i < 27;
        const bool as_img = !memcmp(&got[(size_t)i * 6], &img[(size_t)i * 6], 24);
        const bool as_text = !memcmp(&got[(size_t)i * 6], &text[(size_t)i * 6], 24);
        EXPECT(in ? as_img : as_text);
        if (in && !as_text) differ++;
    }
    EXPECT(differ == 17);   // every image row: the text bias would have picked other experts
    // the per-row outcome of the launches for other chunks: text rows 0, image rows 1, every row covered
    auto rows_of = [&](const std::vector<Span>& spans, int s, int m, bool have_vl) {
        std::vector<RouteLaunch> l2;
        route_launches(spans, s, m, have_vl, l2);
        std::string r((size_t)m, '?');
        for (const RouteLaunch& L : l2)
            for (int i = L.r0; i < L.r0 + L.nr; i++) r[(size_t)i] = L.vl ? 'I' : 't';
        return r;
    };
    const std::vector<Span> two = {{2, 1, 1}, {8, 1, 1}};   // spans 2 .. 5 and 8 .. 11
    EXPECT(rows_of(two, 0, 14, true) == "ttIIIIttIIIItt");
    EXPECT(rows_of(two, 4, 6, true) == "IIttII");            // a chunk from inside one span into the next
    EXPECT(rows_of(two, 12, 5, true) == "ttttt");
    EXPECT(rows_of(two, 0, 14, false) == "tttttttttttttt");   // a model without the image bias: the text bias
    EXPECT(rows_of({}, 0, 5, true) == "ttttt");
    std::vector<RouteLaunch> l3;
    route_launches(two, 12, 5, true, l3);
    EXPECT(l3.size() == 1);   // no image rows: the one launch of a text chunk
    // a pass of <= MAXR rows takes one bias: the image bias for an image pass when the model has one
    const float tb = 1.f, vb = 2.f;
    EXPECT(pick_bias(false, &tb, &vb) == &tb && pick_bias(true, &tb, &vb) == &vb);
    EXPECT(pick_bias(true, &tb, (const float*)nullptr) == &tb && pick_bias(false, &tb, (const float*)nullptr) == &tb);
}

// The Engram look-back stops at the sequence start and at an image (DeepSeek's engram.py NgramHashState: a dead
// token), so no n-gram spans one; image rows are masked.
static void test_engram() {
    const int V = 50;
    std::vector<int32_t> tmap(V);
    for (int i = 0; i < V; i++) tmap[i] = 100 + i;   // compressed ids
    const int64_t pad = 2;
    const int IMG = 49;
    //            0  1  2  3    4    5    6    7   8  9  10
    std::vector<int> toks = {7, 8, 9, IMG, IMG, IMG, IMG, 11, 12, 13, 14};
    std::vector<Span> sp = {{3, 1, 1}};   // positions 3 .. 6
    int64_t tk[4];
    EgCut cut{tmap.data(), V, pad};
    EXPECT(!eg_lookback(cut, toks.data(), 0, sp, tk) && tk[0] == 107 && tk[1] == pad && tk[2] == pad && tk[3] == pad);
    EXPECT(!eg_lookback(cut, toks.data(), 2, sp, tk) && tk[0] == 109 && tk[1] == 108 && tk[2] == 107 && tk[3] == pad);
    for (int p = 3; p <= 6; p++) {   // an image row: masked, nothing of it enters a hash
        EXPECT(eg_lookback(cut, toks.data(), p, sp, tk));
        EXPECT(tk[0] == pad && tk[1] == pad && tk[2] == pad && tk[3] == pad);
    }
    // the first text token after the image: its look-back stops at once
    EXPECT(!eg_lookback(cut, toks.data(), 7, sp, tk) && tk[0] == 111 && tk[1] == pad && tk[2] == pad && tk[3] == pad);
    EXPECT(!eg_lookback(cut, toks.data(), 8, sp, tk) && tk[0] == 112 && tk[1] == 111 && tk[2] == pad && tk[3] == pad);
    EXPECT(!eg_lookback(cut, toks.data(), 9, sp, tk) && tk[0] == 113 && tk[1] == 112 && tk[2] == 111 && tk[3] == pad);
    EXPECT(!eg_lookback(cut, toks.data(), 10, sp, tk) && tk[0] == 114 && tk[1] == 113 && tk[2] == 112 && tk[3] == 111);
    // without pictures: the plain rule (the image token typed as text is an ordinary token)
    EXPECT(!eg_lookback(cut, toks.data(), 7, {}, tk) && tk[0] == 111 && tk[1] == 100 + IMG && tk[2] == 100 + IMG && tk[3] == 100 + IMG);
    EXPECT(!eg_lookback(cut, toks.data(), 1, {}, tk) && tk[0] == 108 && tk[1] == 107 && tk[2] == pad && tk[3] == pad);
    // the gate of a pass (what engram() launches): every row, the rows a mask leaves, or none
    uint8_t m[16];
    EXPECT(eg_gate_plan(sp, 0, 3, m) == EG_ALL);                       // text rows
    EXPECT(eg_gate_plan(sp, 3, 4, m) == EG_NONE);                      // an image pass: no gate launch
    EXPECT(eg_gate_plan(sp, 4, 2, m) == EG_NONE);
    EXPECT(eg_gate_plan(sp, 7, 4, m) == EG_ALL);
    EXPECT(eg_gate_plan(sp, 0, 11, m) == EG_MASKED);                   // a chunk with both: the per-row mask
    for (int i = 0; i < 11; i++) EXPECT(m[i] == (i >= 3 && i <= 6 ? 1 : 0));
    EXPECT(eg_gate_plan(sp, 5, 4, m) == EG_MASKED && m[0] == 1 && m[1] == 1 && m[2] == 0 && m[3] == 0);
    EXPECT(eg_gate_plan({}, 3, 4, m) == EG_ALL && m[0] == 0);
}

// An id at or above the vocabulary never indexes a token table
static void test_guards() {
    const int V = 10;
    EXPECT(tok_ok(0, V) && tok_ok(9, V) && !tok_ok(10, V) && !tok_ok(-1, V) && !tok_ok(1 << 30, V));
    const int good[4] = {0, 3, 9, 1}, bad1[4] = {0, 10, 2, 1}, bad2[3] = {-5, 1, 2};
    EXPECT(ids_ok(good, 4, V) && !ids_ok(bad1, 4, V) && !ids_ok(bad2, 3, V) && ids_ok(good, 0, V));
    // the Engram look-back treats one as dead (its map is never read): the row itself is masked, a later row stops at it
    std::vector<int32_t> tmap(V, 77);
    EgCut cut{tmap.data(), V, 2};
    const int toks[5] = {3, 1 << 30, 4, 5, 6};
    int64_t tk[4];
    EXPECT(eg_lookback(cut, toks, 1, {}, tk) && tk[0] == 2 && tk[1] == 2);
    EXPECT(!eg_lookback(cut, toks, 2, {}, tk) && tk[0] == 77 && tk[1] == 2 && tk[2] == 2 && tk[3] == 2);
    EXPECT(!eg_lookback(cut, toks, 4, {}, tk) && tk[0] == 77 && tk[1] == 77 && tk[2] == 77 && tk[3] == 2);
}

static Pic pic(int start, int n_h, int n_w, uint64_t a, uint64_t b = 1) {
    Pic p;
    p.start = start, p.n_h = n_h, p.n_w = n_w;
    p.fp.a = a, p.fp.b = b;
    return p;
}

static std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; i++) s += d[p[i] >> 4], s += d[p[i] & 15];
    return s;
}
static std::string sha_hex(const std::string& msg, size_t piece = 0) {
    Sha256 h;
    if (piece == 0) h.update(msg.data(), msg.size());
    else
        for (size_t i = 0; i < msg.size(); i += piece) h.update(msg.data() + i, std::min(piece, msg.size() - i));
    uint8_t out[32];
    h.final(out);
    return hex(out, 32);
}
// The fingerprint is a cryptographic hash (SHA-256, FIPS 180-4): pictures come from clients, and the fingerprint
// is all that tells two pictures apart in the encoder cache and in the reuse keys.
static void test_sha256() {
    EXPECT(sha_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT(sha_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string m2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";   // 56 bytes: the length block alone
    EXPECT(sha_hex(m2) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const std::string a1k(1000, 'a');
    EXPECT(sha_hex(a1k) == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    for (size_t piece : {1, 3, 63, 64, 65, 127, 999})   // fed in pieces of any size: the same digest
        EXPECT(sha_hex(a1k, piece) == sha_hex(a1k));
}

// Fingerprints in the reuse keys
static void test_keys() {
    std::vector<uint8_t> px(28 * 14 * 3);
    for (size_t i = 0; i < px.size(); i++) px[i] = (uint8_t)(i * 7 + 3);
    const ImgFp f = img_fp(28, 14, px.data(), px.size());
    // the first 16 bytes of SHA-256(width LE32 | height LE32 | pixels): the server computes the same value
    // (server/ds_vision_pre.py fingerprint; tests/test_dsv4_vision.py holds the same constant)
    uint8_t fb[16];
    fp_bytes(f, fb);
    EXPECT(hex(fb, 16) == "67c10717cb215345f951a7ac4583c1a5");
    EXPECT(fp_from(fb) == f);
    EXPECT(f == img_fp(28, 14, px.data(), px.size()));             // deterministic
    EXPECT(!(f == img_fp(14, 28, px.data(), px.size())));          // the same bytes as another geometry
    std::vector<uint8_t> q = px;
    q[100] ^= 1;
    EXPECT(!(f == img_fp(28, 14, q.data(), q.size())));            // one bit
    q = px;
    q.back() ^= 0x80;
    EXPECT(!(f == img_fp(28, 14, q.data(), q.size())));            // in the last (partial) word
    EXPECT(!(f == img_fp(28, 14, px.data(), px.size() - 1)));      // one byte shorter
    EXPECT(f.a != 0 && f.b != 0 && f.a != f.b);
    const ImgFp z = img_fp(14, 14, nullptr, 0);                    // nothing to read: no crash
    EXPECT(!(z == f));
    EXPECT(!(img_fp(14, 14, nullptr, 0) == img_fp(14, 28, nullptr, 0)));

    const Pic A = pic(10, 2, 3, 0xA), B = pic(10, 2, 3, 0xB), A2 = pic(12, 2, 3, 0xA), C = pic(500, 1, 1, 0xC);
    const std::vector<Pic> none;
    // text only on both sides: any length
    EXPECT(pics_ok(none, none, 0) && pics_ok(none, none, 100000));
    // the same picture at the same place: any length
    EXPECT(pics_ok({A}, {A}, 5) && pics_ok({A}, {A}, 11) && pics_ok({A}, {A}, 100000));
    // another picture under the same tokens: reusable up to the first image token only
    EXPECT(pics_ok({A}, {B}, 10) && !pics_ok({A}, {B}, 11) && !pics_ok({A}, {B}, 100000));
    EXPECT(pics_ok({A}, none, 10) && !pics_ok({A}, none, 11));     // the prompt carries the token as plain text there
    EXPECT(pics_ok(none, {A}, 10) && !pics_ok(none, {A}, 11));
    // the same picture at another place is another prompt
    EXPECT(pics_ok({A}, {A2}, 10) && !pics_ok({A}, {A2}, 11));
    // a follow-up turn that adds a picture: the held conversation (its picture the same) serves all it holds
    EXPECT(pics_ok({A}, {A, C}, 500) && !pics_ok({A}, {A, C}, 501));
    EXPECT(pics_ok({A, C}, {A}, 500) && !pics_ok({A, C}, {A}, 501));
    EXPECT(pics_ok({A, C}, {A, C}, 100000) && !pics_ok({A, C}, {B, C}, 100000) && pics_ok({A, C}, {B, C}, 10));
    EXPECT(!pics_ok({A, C}, {A, pic(500, 1, 1, 0xD)}, 501));
    // the pictures of the first k tokens (what an entry cut there carries)
    EXPECT(pics_cut({A, C}, 10).empty() && pics_cut({A, C}, 11).size() == 1 && pics_cut({A, C}, 501).size() == 2);

    // the pictures against the prompt they were registered for
    const int IMG = 99;
    std::vector<int> ids(30, 1);
    for (int i = 10; i < 20; i++) ids[i] = IMG;    // A's span: 2 * 4 + 2 = 10 tokens at 10
    EXPECT(pics_check({A}, ids.data(), 30, IMG, true).empty());
    EXPECT(pics_check(none, ids.data(), 30, IMG, true).empty());   // the token typed as text: no picture, fine
    ids[15] = 1;
    EXPECT(!pics_check({A}, ids.data(), 30, IMG, true).empty());   // a span position that is not the image token
    ids[15] = IMG;
    EXPECT(!pics_check({A}, ids.data(), 15, IMG, true).empty());   // the span runs past the prompt
    EXPECT(pics_check({A}, ids.data(), 15, IMG, false).empty());   // ... which a prompt part may do
    EXPECT(pics_check({A}, ids.data(), 5, IMG, false).empty());    // (a part that ends before the picture)
    EXPECT(!pics_check({A, pic(15, 1, 1, 0xE)}, ids.data(), 30, IMG, true).empty());   // overlapping spans
    EXPECT(!pics_check({C, A}, ids.data(), 30, IMG, false).empty());                    // not ascending
    EXPECT(!pics_check({pic(-1, 1, 1, 0xE)}, ids.data(), 30, IMG, false).empty());
    // a prompt that is fed needs every picture's rows; a reuse probe does not
    EXPECT(!pics_check({A}, ids.data(), 30, IMG, true, true).empty());
    Pic Ar = A;
    Ar.rows = std::make_shared<const std::vector<uint16_t>>(2 * 3 * 4, (uint16_t)1);
    EXPECT(pics_check({Ar}, ids.data(), 30, IMG, true, true).empty());
}

// The tower's rows are checked before they are kept: a value that is not finite (an overflow inside the tower) never
// reaches the encoder cache or a prompt
static void test_rows_finite() {
    std::vector<uint16_t> r(64, 0x3f80);   // 1.0
    EXPECT(rows_finite(r.data(), r.size()));
    r[10] = 0x0000, r[11] = 0x8000, r[12] = 0x7f7f, r[13] = 0xff7f;   // zeros, the largest finite values
    EXPECT(rows_finite(r.data(), r.size()));
    for (uint16_t bad : {(uint16_t)0x7f80, (uint16_t)0xff80, (uint16_t)0x7fc0, (uint16_t)0xffff}) {   // +inf, -inf, NaNs
        std::vector<uint16_t> q = r;
        q[63] = bad;
        EXPECT(!rows_finite(q.data(), q.size()));
        q = r;
        q[0] = bad;
        EXPECT(!rows_finite(q.data(), q.size()));
    }
    EXPECT(rows_finite(nullptr, 0));
}

static EncCache::Rows rows_of(size_t n, uint16_t v) { return std::make_shared<const std::vector<uint16_t>>(n, v); }

// The encoder-output cache (fingerprint -> the aligner's rows), least recently used first out, a byte limit
static void test_cache() {
    ImgFp k1{1, 1}, k2{2, 1}, k3{3, 1}, k4{4, 1};
    EncCache c(1000);                         // bytes: rows are 2 bytes a value
    EXPECT(c.find(k1) == nullptr && c.misses == 1 && c.hits == 0);
    c.put(k1, rows_of(200, 1));               // 400 bytes
    c.put(k2, rows_of(200, 2));               // 800
    EXPECT(c.bytes() == 800 && c.entries() == 2);
    EXPECT(c.find(k1) != nullptr && (*c.find(k1))[0] == 1 && c.hits == 2);   // k1 is now the most recent
    c.put(k3, rows_of(200, 3));               // 1200 > 1000: the least recent (k2) goes
    EXPECT(c.bytes() == 800 && c.entries() == 2);
    EXPECT(c.find(k2) == nullptr && c.find(k1) != nullptr && c.find(k3) != nullptr);
    // an entry larger than the whole cache is not kept, and evicts nothing
    c.put(k4, rows_of(600, 4));
    EXPECT(c.bytes() == 800 && c.entries() == 2 && c.find(k4) == nullptr);
    // rows a conversation still holds are found again after their eviction (never encoded twice while alive)
    EncCache::Rows held = rows_of(200, 9);
    ImgFp k9{9, 9};
    c.put(k9, held);                          // evicts the least recent of k1 / k3
    c.put(k2, rows_of(200, 2));               // evicts another one
    c.put(k4, rows_of(200, 4));               // k9 leaves the cache's own list here
    EXPECT(c.entries() == 2 && c.bytes() == 800);
    EncCache::Rows again = c.find(k9);
    EXPECT(again == held);                    // the very same rows
    held.reset();
    again.reset();
    // putting the same key again replaces it (no double count)
    c.put(k4, rows_of(100, 5));
    EXPECT(c.find(k4) != nullptr && (*c.find(k4))[0] == 5);
    size_t sum = 0;
    for (const ImgFp& k : {k1, k2, k3, k4, k9})
        if (auto r = c.find(k)) sum += r->size() * 2;
    EXPECT(sum == c.bytes() && c.bytes() <= 1000);
    // peek: a look for a reuse probe. It counts as neither a hit nor a miss, and it does not make the entry recent
    {
        EncCache pc(1000);
        pc.put(k1, rows_of(200, 1));
        pc.put(k2, rows_of(200, 2));                  // k1 is the least recent
        const long h0 = pc.hits, m0 = pc.misses;
        EXPECT(pc.peek(k1) != nullptr && (*pc.peek(k1))[0] == 1 && pc.peek(k3) == nullptr);
        EXPECT(pc.hits == h0 && pc.misses == m0);
        pc.put(k3, rows_of(200, 3));                  // over the limit: k1 goes although it was just peeked at
        EXPECT(pc.peek(k1) == nullptr && pc.peek(k2) != nullptr && pc.peek(k3) != nullptr);
        EncCache::Rows live = rows_of(200, 7);        // rows a conversation holds: seen by peek, not taken back
        pc.put(k4, live);
        pc.put(k1, rows_of(200, 1));                  // (k2, k3 or k4 leave the kept list as the limit asks)
        pc.put(k2, rows_of(200, 2));
        const size_t n0 = pc.entries(), b0 = pc.bytes();
        EXPECT(pc.peek(k4) == live && pc.entries() == n0 && pc.bytes() == b0);
        EXPECT(pc.hits == h0 && pc.misses == m0);
    }
    // a limit of 0: nothing is kept (every picture is encoded again unless a conversation holds its rows)
    EncCache off(0);
    off.put(k1, rows_of(10, 1));
    EXPECT(off.entries() == 0 && off.bytes() == 0 && off.find(k1) == nullptr);
    EncCache::Rows live = rows_of(10, 7);
    off.put(k2, live);
    EXPECT(off.find(k2) == live && off.entries() == 0);
}

// The cache from several threads at once (the server's vision worker encodes ahead while the scheduler thread looks
// pictures up): many puts, finds and peeks over a few fingerprints, a small byte limit so entries are evicted all the
// time. Without the cache's lock this corrupts its list and map (a crash, or the checks below).
static void test_cache_threads() {
    EncCache c(4000);   // room for 10 pictures of 200 values
    std::atomic<long> wrong{0}, found{0};
    auto work = [&](int t) {
        for (int i = 0; i < 20000; i++) {
            const int k = (i * 7 + t * 3) % 32;
            const ImgFp fp{(uint64_t)k + 1, 77};
            if (i % 3 == 0) c.put(fp, rows_of(200, (uint16_t)k));
            else if (EncCache::Rows r = i % 3 == 1 ? c.find(fp) : c.peek(fp)) {
                found++;
                if (r->size() != 200 || (*r)[0] != (uint16_t)k || (*r)[199] != (uint16_t)k) wrong++;   // another picture's rows
            }
            if (c.bytes() > 4000 || c.entries() > 10) wrong++;
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < 8; t++) th.emplace_back(work, t);
    for (auto& x : th) x.join();
    EXPECT(wrong == 0 && found > 0);
    EXPECT(c.bytes() == c.entries() * 400 && c.entries() <= 10);
    EXPECT(c.hits + c.misses > 0);
}

// One encode per picture however many threads ask (EncOnce): the worker thread encodes a queued request's pictures
// while the scheduler thread may ask for the same one.
static void test_once() {
    using Rows = EncCache::Rows;
    const ImgFp a{1, 2}, b{3, 4};
    {   // a miss runs the encode here and keeps the rows; a hit runs nothing
        EncCache c(100000);
        EncOnce once(c);
        int runs = 0;
        std::string err = "x";
        EncOnce::How how = EncOnce::WAITED;
        Rows r = once.get(a, [&](std::string&) { runs++; return rows_of(10, 5); }, err, &how);
        EXPECT(r && r->size() == 10 && runs == 1 && how == EncOnce::RAN && c.peek(a) == r && once.in_flight() == 0);
        Rows r2 = once.get(a, [&](std::string&) { runs++; return rows_of(10, 6); }, err, &how);
        EXPECT(r2 == r && runs == 1 && how == EncOnce::HIT);
        Rows r3 = once.get(a, [&](std::string&) { runs++; return rows_of(10, 6); }, err);   // (how is optional)
        EXPECT(r3 == r && runs == 1);
    }
    {   // a failed encode keeps nothing and says why; the next call tries again
        EncCache c(100000);
        EncOnce once(c);
        int runs = 0;
        std::string err;
        EncOnce::How how = EncOnce::HIT;
        Rows r = once.get(a, [&](std::string& e) { runs++; e = "tower failed"; return Rows(); }, err, &how);
        EXPECT(!r && err == "tower failed" && how == EncOnce::RAN && c.entries() == 0 && once.in_flight() == 0);
        err.clear();
        r = once.get(a, [&](std::string&) { runs++; return rows_of(4, 1); }, err, &how);
        EXPECT(r && runs == 2 && err.empty() && how == EncOnce::RAN);
        r = once.get(b, [&](std::string&) { return Rows(); }, err);   // no rows and no reason: still a failure with one
        EXPECT(!r && !err.empty());
    }
    {   // eight threads, one picture: one encode, everybody gets its rows; meanwhile another picture's encode starts
        EncCache c(100000);
        EncOnce once(c);
        std::atomic<int> runs{0}, got{0}, entered{0}, b_done{0}, ran{0}, waited{0};
        std::atomic<bool> go{false};
        Rows first;
        auto slow = [&](std::string&) {
            runs++;
            entered++;
            while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return rows_of(10, 9);
        };
        std::vector<std::thread> th;
        std::vector<Rows> out(8);
        for (int t = 0; t < 8; t++)
            th.emplace_back([&, t] {
                std::string err;
                EncOnce::How how = EncOnce::HIT;
                out[(size_t)t] = once.get(a, slow, err, &how);
                if (out[(size_t)t]) got++;
                if (how == EncOnce::RAN) ran++;
                if (how == EncOnce::WAITED) waited++;
            });
        for (int i = 0; i < 20000 && once.waiting() < 7; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        EXPECT(runs == 1 && once.in_flight() == 1 && once.waiting() == 7);   // the other seven wait on the first
        std::thread other([&] {   // (the gate holds no lock while an encode runs: another picture is not held up by it)
            std::string err;
            if (once.get(b, [&](std::string&) { return rows_of(3, 1); }, err)) b_done = 1;
        });
        other.join();
        EXPECT(b_done == 1 && runs == 1);
        go = true;
        for (auto& x : th) x.join();
        EXPECT(runs == 1 && got == 8 && once.in_flight() == 0 && ran == 1 && waited == 7);
        for (int t = 1; t < 8; t++) EXPECT(out[(size_t)t] == out[0]);
    }
    {   // a failure reaches every waiter; an exception too (nobody waits forever), and it leaves the gate usable
        EncCache c(100000);
        EncOnce once(c);
        std::atomic<int> runs{0}, failed{0}, entered{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++)
            th.emplace_back([&] {
                std::string err;
                Rows r = once.get(a, [&](std::string& e) {
                    runs++;
                    entered++;
                    while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    e = "not finite";
                    return Rows();
                }, err);
                if (!r && err == "not finite") failed++;
            });
        for (int i = 0; i < 20000 && once.waiting() < 3; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        go = true;
        for (auto& x : th) x.join();
        EXPECT(failed == 4 && runs == 1 && c.entries() == 0 && once.waiting() == 0);
        bool threw = false;
        std::string err;
        try {
            (void)once.get(b, [&](std::string&) -> Rows { throw std::runtime_error("no memory"); }, err);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT(threw && once.in_flight() == 0);
        EXPECT(once.get(b, [&](std::string&) { return rows_of(3, 1); }, err) != nullptr);
    }
    {   // rows encoded ahead belong to the cache alone once the call returned (no flight and no gate keeps them): the
        // byte limit evicts them like any others, so the pictures of a request that was cancelled pin nothing
        EncCache c(400);   // room for one picture of 200 values
        EncOnce once(c);
        std::string err;
        std::weak_ptr<const std::vector<uint16_t>> w;
        {
            Rows r = once.get(a, [&](std::string&) { return rows_of(200, 1); }, err);
            w = r;
        }
        EXPECT(!w.expired() && w.use_count() == 1 && c.entries() == 1);
        EXPECT(once.get(b, [&](std::string&) { return rows_of(200, 2); }, err) != nullptr);
        EXPECT(w.expired() && c.entries() == 1 && c.bytes() == 400 && once.in_flight() == 0);
    }
    {   // with a cache that keeps nothing the rows still reach the caller (and a waiter), alive while somebody holds them
        EncCache c(0);
        EncOnce once(c);
        std::string err;
        int runs = 0;
        Rows r = once.get(a, [&](std::string&) { runs++; return rows_of(10, 5); }, err);
        EXPECT(r && c.entries() == 0);
        EXPECT(once.get(a, [&](std::string&) { runs++; return rows_of(10, 5); }, err) == r && runs == 1);
        r.reset();
        EXPECT(once.get(a, [&](std::string&) { runs++; return rows_of(10, 5); }, err) && runs == 2);
    }
}

// Rows encoded ahead are held for their request (EncPins): the encoder cache alone would drop them under load, or keep
// nothing at all with a limit of 0, and the request's start would run the tower again on the engine's thread.
static void test_pins() {
    using Rows = EncCache::Rows;
    const ImgFp a{1, 2}, b{3, 4}, c{5, 6};
    {
        EncPins p(1000);   // bytes
        EXPECT(p.pin(a, rows_of(200, 1)) && p.bytes() == 400 && p.count() == 1);
        EXPECT(p.pin(a, rows_of(200, 1)) && p.bytes() == 400 && p.count() == 1);   // held twice, the bytes once
        EXPECT(p.pin(b, rows_of(200, 2)) && p.bytes() == 800 && p.count() == 2);
        EXPECT(!p.pin(c, rows_of(200, 3)) && p.bytes() == 800 && p.count() == 2 && p.refused == 1);   // over the bound: not held
        EXPECT(!p.pin(c, nullptr) && p.refused == 1);
        EXPECT(p.unpin(a) && p.bytes() == 800);          // the second holder still has it
        EXPECT(p.unpin(a) && p.bytes() == 400 && p.count() == 1);
        EXPECT(!p.unpin(a) && !p.unpin(c) && p.bytes() == 400);   // not held: nothing changes
        EXPECT(p.pin(c, rows_of(200, 3)) && p.bytes() == 800);
        EXPECT(p.unpin(b) && p.unpin(c) && p.bytes() == 0 && p.count() == 0);
    }
    {   // one picture larger than the whole bound is still held when nothing else is; a bound of 0 holds nothing
        EncPins p(100);
        EXPECT(p.pin(a, rows_of(200, 1)) && !p.pin(b, rows_of(1, 1)) && p.bytes() == 400);
        EncPins off(0);
        EXPECT(!off.pin(a, rows_of(1, 1)) && off.bytes() == 0);
    }
    {   // a pin keeps the rows alive, its end frees them
        EncPins p(1000);
        std::weak_ptr<const std::vector<uint16_t>> w;
        {
            Rows r = rows_of(100, 1);
            w = r;
            EXPECT(p.pin(a, r));
        }
        EXPECT(!w.expired());
        EXPECT(p.unpin(a) && w.expired());
    }
    {   // any thread: eight threads pin and unpin their own and a shared picture
        EncPins p(1 << 20);
        std::atomic<long> bad{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; t++)
            th.emplace_back([&, t] {
                const ImgFp mine{(uint64_t)100 + t, 9};
                for (int i = 0; i < 5000; i++) {
                    if (!p.pin(mine, rows_of(10, 1)) || !p.pin(a, rows_of(10, 2))) bad++;
                    if (!p.unpin(mine) || !p.unpin(a)) bad++;
                }
            });
        for (auto& x : th) x.join();
        EXPECT(bad == 0 && p.bytes() == 0 && p.count() == 0);
    }
    // the reviewer's load case in small: 8 queued requests of 4 new pictures each, a cache that holds 2 pictures (and
    // one that holds none). Every picture is encoded ahead and held; when the requests start, in order, every lookup
    // finds its rows: the tower ran once per picture and never at a start. Without the pins most starts encode again.
    for (int cap : {800, 0})
        for (int with_pins = 1; with_pins >= 0; with_pins--) {
            EncCache cache((size_t)cap);
            EncOnce once(cache);
            EncPins pins(1 << 20);
            int tower = 0, at_start = 0;
            std::string err;
            auto enc = [&](std::string&) { tower++; return rows_of(200, 7); };
            auto fp = [](int i) { return ImgFp{(uint64_t)1000 + i, (uint64_t)7 * i + 1}; };
            for (int i = 0; i < 32; i++) {   // the worker: dsv4_encode_image
                Rows r = once.get(fp(i), enc, err, nullptr, false);
                if (with_pins) EXPECT(pins.pin(fp(i), r));
            }
            if (with_pins) {   // a second request brings pictures the first one already had encoded: found, the tower not run,
                               // held once more; these looks of the worker are no cache hits of a prompt, nor misses
                const long miss0 = cache.misses;
                for (int i = 0; i < 4; i++) {
                    EncOnce::How how = EncOnce::RAN;
                    Rows r = once.get(fp(i), enc, err, &how, false);
                    EXPECT(how == EncOnce::HIT && pins.pin(fp(i), r) && pins.unpin(fp(i)));
                }
                EXPECT(!cache.find(ImgFp{9, 9}, false) && cache.misses == miss0);
            }
            EXPECT(tower == 32 && cache.hits == 0);   // (the worker's own lookups are no cache hits of a start)
            for (int req = 0; req < 8; req++) {   // the starts: dsv4_add_image, the rows then held by the request
                std::vector<Rows> want;
                for (int k = 0; k < 4; k++) {
                    EncOnce::How how = EncOnce::RAN;
                    want.push_back(once.get(fp(req * 4 + k), enc, err, &how));
                    at_start += how != EncOnce::HIT;
                }
            }
            if (with_pins) EXPECT(at_start == 0 && tower == 32 && cache.hits == 32);
            else EXPECT(at_start >= 24 && tower == 32 + at_start);
            for (int i = 0; i < 32 && with_pins; i++) EXPECT(pins.unpin(fp(i)));   // the requests ended
            EXPECT(pins.bytes() == 0 && cache.bytes() <= (size_t)cap);
        }
}

int main() {
    test_grid();
    test_rows();
    test_ranges();
    test_bias_plan();
    test_engram();
    test_guards();
    test_sha256();
    test_keys();
    test_rows_finite();
    test_cache();
    test_cache_threads();
    test_once();
    test_pins();
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("dsv4_vision_plan_unit: ok\n");
    return 0;
}
