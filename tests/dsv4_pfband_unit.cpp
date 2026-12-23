// CPU-only unit test of the banded prefill's host logic (src/dsv4/dsv4_pfband.h) [dsv4-pf-band]: the band plan (where
// a prefill pass is cut for a time budget), the band header a parked sequence carries (round trip, and refused by
// another build, another --max-ctx or a state that does not fit the sequence), the rows in flight, and the continuation
// that cannot take the prefill buffers again.
// Build: g++ -std=c++20 -O1 -Isrc tests/dsv4_pfband_unit.cpp -o /tmp/pfb && /tmp/pfb
#include "dsv4/dsv4_pfband.h"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace dsv4band;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static const Layout L;   // the DSV4 constants (dsv4.h)
static const Cost C;                                   // the default CPU expert lane
static const Cost CE = cost_for_lane(false, 70.0);     // the lane off

static double longest_band(const std::vector<int>& cuts, int n, bool cone, bool lo) {
    double m = 0;
    int p = 0;
    for (size_t i = 0; i <= cuts.size(); i++) {
        const int q = i < cuts.size() ? cuts[i] : layer_end(lo, L);
        m = std::max(m, band_ms(p, q, n, cone, 16, L, C));
        p = q;
    }
    return m;
}

static void test_plan() {
    // no budget, no rows: one band
    EXPECT(plan(3542, true, false, 0, 16, L, C).empty());
    EXPECT(plan(3542, true, false, -5, 16, L, C).empty());
    EXPECT(plan(0, true, false, 600, 16, L, C).empty());
    // the cone: layers above cand_src run 127 x (nl - l) + 1 + cone_m rows at most
    EXPECT(layer_rows(20, 3542, true, 16, L) == 3542);
    EXPECT(layer_rows(21, 3542, true, 16, L) == 127 * 19 + 17);
    EXPECT(layer_rows(39, 3542, true, 16, L) == 127 + 17);
    EXPECT(layer_rows(39, 3542, false, 16, L) == 3542);
    EXPECT(layer_rows(39, 100, true, 16, L) == 100);
    // the model in real ms (refit on whole passes: default lane 27 ms per layer + 0.010 ms per row and layer; with the
    // lane off 13 + 0.0094): 3,542 rows ~2.07 s (measured 1.96-2.02 s), ~1.46 s with the lane off. A 600 ms budget:
    // 4 bands of about equal cost, each within the budget plus the slack, cuts strictly increasing, never inside the
    // drafter's layers
    const double tot = band_ms(0, 40, 3542, true, 16, L, C);
    EXPECT(tot > 1950 && tot < 2200);
    const double totE = band_ms(0, 40, 3542, true, 16, L, CE);
    EXPECT(totE > 1350 && totE < 1550);
    std::vector<int> p = plan(3542, true, false, 600, 16, L, C);
    EXPECT(p.size() == 3);
    EXPECT(plan(3542, true, false, 800, 16, L, C).size() == 2);    // (800 ms: 3 bands)
    EXPECT(plan(3542, true, false, 800, 16, L, CE).size() == 1);   // (the lane off: 2 bands, one yield)
    for (size_t i = 0; i < p.size(); i++) {
        EXPECT(p[i] >= 1 && p[i] <= L.ds_t0);
        if (i) EXPECT(p[i] > p[i - 1]);
    }
    EXPECT(longest_band(p, 3542, true, false) <= 600 * (1 + kSlack));
    EXPECT(longest_band(p, 3542, true, false) < tot / 4 * 1.15);   // (about equal shares)
    // a pass only a little over the budget is not cut into a sliver: one band
    EXPECT(plan(3542, true, false, tot / (1 + kSlack / 2), 16, L, C).empty());
    // a budget twice the pass: one band; half of it: two
    EXPECT(plan(3542, true, false, 2 * tot, 16, L, C).empty());
    EXPECT(plan(3542, true, false, tot / 2 + 1, 16, L, C).size() == 1);
    // the same inputs give the same cuts (a continuation can trust the plan it carries)
    EXPECT(plan(3542, true, false, 600, 16, L, C) == p);
    // a tiny budget: at most kMaxCuts cuts, inside the allowed boundaries, still about equal bands (review F2: a plan
    // that asked for more bands and kept only the first kMaxCuts cuts left one huge last band)
    std::vector<int> t = plan(3542, true, false, 1, 16, L, C);
    EXPECT((int)t.size() == kMaxCuts && t.back() <= L.ds_t0 && t.front() >= 1);
    for (size_t i = 1; i < t.size(); i++) EXPECT(t[i] > t[i - 1]);
    {   // the longest band <= max(budget x (1 + slack), total / (kMaxCuts + 1)) plus one layer's step (cuts are layer
        // boundaries), for prompt sizes and budgets the reviewer found bad (10240 @ 300, 10240 @ 200, 4000 @ 100)
        const int ns[] = {4000, 10240, 3542, 1500};
        const double bs[] = {100, 200, 300, 450, 600};
        for (int n : ns)
            for (double b : bs)
                for (int lo = 0; lo < 2; lo++) {
                    const std::vector<int> q2 = plan(n, true, lo != 0, b, 16, L, C);
                    const double tot2 = band_ms(0, layer_end(lo != 0, L), n, true, 16, L, C);
                    double step = 0;   // the costliest single layer
                    for (int l = 0; l < layer_end(lo != 0, L); l++) step = std::max(step, band_ms(l, l + 1, n, true, 16, L, C));
                    const double bound = std::max(b * (1 + kSlack), tot2 / (kMaxCuts + 1)) + step;
                    if (tot2 > kMinPassMs) EXPECT(longest_band(q2, n, true, lo != 0) <= bound);
                    EXPECT((int)q2.size() <= kMaxCuts);
                }
    }
    // review F5: a pass that models at kMinPassMs or less is never cut, whatever the budget (it would only pay a yield);
    // above it the budget decides; the threshold is a parameter. In real ms the floor is 600: the decoders' gap is
    // about the pass + 0.2 s, so a pass of 0.6 s keeps it near 0.8 s. With the default lane no pass is that short
    // (40 x 27 ms already); with the lane off a 150-token pass is, and a 738-token one (782 ms) is not: it is cut
    {
        EXPECT(kMinPassMs == 600.0);
        const double t150 = band_ms(0, 40, 150, true, 16, L, CE);
        EXPECT(t150 < kMinPassMs);
        EXPECT(band_ms(0, 40, 150, true, 16, L, C) > kMinPassMs);
        EXPECT(plan(150, true, false, 100, 16, L, CE).empty());
        EXPECT(!plan(150, true, false, 100, 16, L, CE, 0).empty());
        const double t738 = band_ms(0, 40, 738, true, 16, L, CE);
        EXPECT(t738 > kMinPassMs && t738 < 900);
        EXPECT(plan(738, true, false, 500, 16, L, CE).size() == 1);      // (the floor of before, 900, left it uncut)
        EXPECT(plan(738, true, false, 500, 16, L, CE, 900).empty());
        EXPECT(!plan(3542, true, false, 600, 16, L, C, kMinPassMs).empty());
        EXPECT(plan(3542, true, false, 600, 16, L, C, 5000).empty());
    }
    // a chunk that stops after layer cand_src ([dsv4-ctx2-xcone]): cuts only below its end
    std::vector<int> q = plan(10240, true, true, 600, 16, L, C);
    EXPECT(!q.empty());
    for (int c : q) EXPECT(c >= 1 && c <= L.cand_src);
    // without the cone every layer runs every row: more modelled time, more bands
    EXPECT(plan(3542, false, false, 500, 16, L, C).size() > plan(3542, true, false, 500, 16, L, C).size());
}

static void test_cost_for_lane() {
    // the refit (whole prefill passes on the member's host): the default CPU expert lane 27 / 0.010; the lane off
    // (DSV4_NOCPUPF=1, or DSV4_CPUPF_MAX=0) 13 / 0.0094, and so with its rate model at 16 GB/s or less
    // (DSV4_CPUPF_BW=16 measured within 3 % of the lane off); a rate between the two keeps the default
    const Cost d = cost_for_lane(true, 70.0), e = cost_for_lane(false, 70.0);
    EXPECT(d.layer_ms == 27.0 && d.row_ms == 0.010 && d.layer_ms_off == 13.0 && d.row_ms_off == 0.0094);
    EXPECT(C.layer_ms == d.layer_ms && C.row_ms == d.row_ms);   // (the struct's defaults: the default lane)
    EXPECT(d.lane_minn == 1 && e.lane_minn == kNoLane);         // (lane at every layer / never)
    EXPECT(layer_ms(0, 3542, true, 16, L, e) == 13.0 + 0.0094 * 3542);
    const Cost b16 = cost_for_lane(true, 16.0), b30 = cost_for_lane(true, 30.0);
    EXPECT(b16.lane_minn == kNoLane);
    EXPECT(b30.lane_minn == d.lane_minn);
}

static void test_lane_per_layer() {
    // the CPU expert lane runs for a layer only when that layer's MoE call has at least
    // DSV4_CPUPF_MINN rows (512): a layer of fewer rows costs the lane-off model, also with the lane on
    const Cost on = cost_for_lane(true, 70.0, 512), off = cost_for_lane(false, 70.0, 512);
    EXPECT(on.lane_minn == 512 && off.lane_minn > (1 << 29));
    EXPECT(layer_ms(0, 9, true, 16, L, on) == layer_ms(0, 9, true, 16, L, off));       // 9 rows: no lane
    EXPECT(layer_ms(0, 200, true, 16, L, on) == layer_ms(0, 200, true, 16, L, off));   // 200 rows: no lane
    EXPECT(layer_ms(0, 600, true, 16, L, on) > layer_ms(0, 600, true, 16, L, off));    // 600 rows: the lane
    EXPECT(layer_ms(0, 600, true, 16, L, on) == 27.0 + 0.010 * 600);
    // a cone layer of 600 rows past layer 36 holds fewer than 512 rows (127 x 3 + 17 at layer 37): no lane there
    EXPECT(layer_rows(36, 600, true, 16, L) >= 512 && layer_rows(37, 600, true, 16, L) < 512);
    EXPECT(layer_ms(36, 600, true, 16, L, on) > layer_ms(36, 600, true, 16, L, off));
    EXPECT(layer_ms(37, 600, true, 16, L, on) == layer_ms(37, 600, true, 16, L, off));
    // the whole pass: 600 rows with the lane on cost less than the lane at every layer would say
    Cost every = on;
    every.lane_minn = 1;
    EXPECT(band_ms(0, 40, 600, true, 16, L, on) < band_ms(0, 40, 600, true, 16, L, every));
    EXPECT(band_ms(0, 40, 200, true, 16, L, on) == band_ms(0, 40, 200, true, 16, L, off));
    // the struct's defaults: the lane at every layer (lane_minn 1), as before
    EXPECT(C.lane_minn == 1);
    // one model for another host (DSV4_PFBAND_LAYER_MS / _ROW_MS) sets both halves
    const Cost o = with_override(on, 20.0, 0.02);
    EXPECT(layer_ms(0, 600, true, 16, L, o) == 20.0 + 0.02 * 600 && layer_ms(0, 9, true, 16, L, o) == 20.0 + 0.02 * 9);
    EXPECT(with_override(on, -1, -1).layer_ms == on.layer_ms);   // (< 0: no override)
}

static void test_env_ms() {
    // nit: DSV4_PFBAND_*_MS: a finite number >= 0, else the default (a NaN or inf model would break every plan)
    double v = -1;
    EXPECT(parse_ms("12.5", &v) && v == 12.5);
    EXPECT(parse_ms("0", &v) && v == 0);
    EXPECT(!parse_ms(nullptr, &v) && !parse_ms("", &v) && !parse_ms("nan", &v) && !parse_ms("inf", &v));
    EXPECT(!parse_ms("-3", &v) && !parse_ms("1e400", &v) && !parse_ms("12ms", &v) && !parse_ms("x", &v));
}

static void test_forced_cuts() {
    // DSV4_PFBAND_CUTS: the given layers, inside the pass's allowed range, ascending, no repeats, at most kMaxCuts
    EXPECT(parse_cuts(nullptr, false, L).empty());
    EXPECT(parse_cuts("", false, L).empty());
    EXPECT((parse_cuts("14,7", false, L) == std::vector<int>{7, 14}));
    EXPECT((parse_cuts(" 7, 7 ,x,26", false, L) == std::vector<int>{7, 26}));
    EXPECT((parse_cuts("0,38,39,40,-3,37", false, L) == std::vector<int>{37}));   // (no cut at 0 or in the drafter's layers)
    EXPECT((parse_cuts("10,25", true, L) == std::vector<int>{10}));              // (a lo pass ends at layer cand_src)
    EXPECT(parse_cuts("1,2,3,4,5,6,7,8,9,10", false, L).size() == (size_t)kMaxCuts);
    // review F3: banding needs a held part small enough to prefill again if a continuation must rebuild it
    EXPECT(may_band(0, kMaxHeld) && may_band(kMaxHeld, kMaxHeld) && !may_band(kMaxHeld + 1, kMaxHeld));
    EXPECT(may_band(1 << 30, 0));   // (0 = no limit)
}

static Hdr sample_hdr(int pos, int n, int cut, int a, int maxctx) {
    Hdr h;
    h.sig = layout_sig(L, 5);
    h.maxctx = maxctx;
    h.s = pos;
    h.n = n;
    h.l = cut;
    h.a = a;
    h.selk = 512;
    h.snap_req = pos + n - 1;
    h.snap_got[0] = 1;
    h.candw = cand_width(pos, n, cut, maxctx / L.cand_bs + 1, L);
    h.ncut = 1;
    h.cuts[0] = 30;
    h.rows = (long long)rows_bytes(n - a, h.candw, L);
    return h;
}

static void test_header() {
    const int MC = 1 << 20, CH = 10240;
    // review F11: no padding bytes (the header is copied into the blob byte for byte), the cut list has kMaxCuts places,
    // and the header's size is part of the build signature
    static_assert(std::has_unique_object_representations_v<Hdr>);
    static_assert(sizeof(Hdr().cuts) / sizeof(int) == kMaxCuts);
    EXPECT(sizeof(Hdr) % 8 == 0);
    const uint32_t sig = layout_sig(L, 5);
    // round trip through bytes (the blob): equal fields, valid against the sequence it was made with
    const Hdr h = sample_hdr(4, 3542, 24, 640, MC);
    std::vector<unsigned char> b(sizeof h);
    memcpy(b.data(), &h, sizeof h);
    Hdr r;
    memcpy(&r, b.data(), sizeof r);
    EXPECT(memcmp(&r, &h, sizeof h) == 0);
    EXPECT(valid(r, sig, MC, 4, 4 + 3542, CH, L));
    // a fresh prompt: the pass starts at position 0 (the sequence holds nothing complete yet)
    EXPECT(valid(sample_hdr(0, 3542, 9, 0, MC), sig, MC, 0, 3542, CH, L));
    // another build (other constants or another header version), another --max-ctx: refused
    Layout l2 = L;
    l2.itopk = 1024;
    EXPECT(!valid(r, layout_sig(l2, 5), MC, 4, 4 + 3542, CH, L));
    EXPECT(!valid(r, layout_sig(L, 6), MC, 4, 4 + 3542, CH, L));
    EXPECT(layout_sig(L, 5) != layout_sig(L, 4));
    EXPECT(!valid(r, sig, MC / 2, 4, 4 + 3542, CH, L));
    // a state that does not fit the sequence: other complete positions, other tokens, more rows than the buffers
    EXPECT(!valid(r, sig, MC, 5, 5 + 3542, CH, L));
    EXPECT(!valid(r, sig, MC, 4, 4 + 3541, CH, L));
    EXPECT(!valid(r, sig, MC, 4, 4 + 3542, 3000, L));
    auto bad = [&](void (*f)(Hdr&)) {
        Hdr x = h;
        f(x);
        return !valid(x, sig, MC, 4, 4 + 3542, CH, L);
    };
    EXPECT(bad([](Hdr& x) { x.magic ^= 1; }));
    EXPECT(bad([](Hdr& x) { x.l = 0; }));                         // (a band runs at least one layer)
    EXPECT(bad([](Hdr& x) { x.l = 38; x.cuts[0] = 39; }));        // (inside the drafter's layers)
    EXPECT(bad([](Hdr& x) { x.a = 3542; }));
    EXPECT(bad([](Hdr& x) { x.l = 12; x.candw = 0; x.cuts[0] = 20; }));   // rows dropped below the cone: impossible
    EXPECT(bad([](Hdr& x) { x.candw -= 1; }));
    EXPECT(bad([](Hdr& x) { x.rows += 1; }));
    EXPECT(bad([](Hdr& x) { x.snap_req = 3; }));                  // (before the pass)
    EXPECT(bad([](Hdr& x) { x.snap_req = (1 << 20) + 1; }));      // (past the context)
    {   // the prompt-end snapshot of a call whose later chunk holds it: past this pass, still valid
        Hdr x = h;
        x.snap_req = 4 + 3542 + 9000;
        EXPECT(valid(x, sig, MC, 4, 4 + 3542, CH, L));
    }
    EXPECT(bad([](Hdr& x) { x.snap_got[2] = 7; }));
    EXPECT(bad([](Hdr& x) { x.cuts[0] = 20; }));                  // (a later cut below the next layer)
    EXPECT(bad([](Hdr& x) { x.ncut = kMaxCuts + 1; }));
    EXPECT(bad([](Hdr& x) { x.lo = 1; }));                        // (a lo pass ends at cand_src: layer 24 is past it)
    EXPECT(bad([](Hdr& x) { x.selk = -1; }));
    // a > 0 only past cand_src (valid at its first layer), never a cut past ds_t0, candw by the cut
    {
        Hdr x = sample_hdr(4, 3542, L.cand_src + 1, 640, MC);
        x.ncut = 0;
        EXPECT(valid(x, sig, MC, 4, 4 + 3542, CH, L));
        x = sample_hdr(4, 3542, L.cand_src, 64, MC);
        x.ncut = 0;
        EXPECT(!valid(x, sig, MC, 4, 4 + 3542, CH, L));
        x = sample_hdr(4, 3542, L.ds_t0, 0, MC);
        x.ncut = 0;
        x.a = 640;
        x.rows = (long long)rows_bytes(3542 - 640, x.candw, L);
        EXPECT(valid(x, sig, MC, 4, 4 + 3542, CH, L));
        x.l = L.ds_t0 + 1;
        x.candw = cand_width(4, 3542, x.l, MC / L.cand_bs + 1, L);
        EXPECT(!valid(x, sig, MC, 4, 4 + 3542, CH, L));
        x = sample_hdr(4, 3542, 12, 0, MC);
        x.ncut = 0;
        EXPECT(x.candw == 0 && valid(x, sig, MC, 4, 4 + 3542, CH, L));   // (no candidate bytes before layer cand_src ran)
        x.candw = 10;
        EXPECT(!valid(x, sig, MC, 4, 4 + 3542, CH, L));
    }
    for (int n : {600, 3542, 10240})
        for (double b : {1.0, 50.0, 600.0})
            for (int c : plan(n, true, false, b, 16, L, C)) EXPECT(c >= 1 && c <= L.ds_t0);   // (no cut past ds_t0)
}

static void test_rows() {
    // candidate blocks: none before layer cand_src wrote them; after it the blocks the pass's positions reach
    const int ldc = (1 << 20) / 8 + 1;
    EXPECT(cand_width(0, 3542, 20, ldc, L) == 0);
    EXPECT(cand_width(0, 3542, 21, ldc, L) == (3542 + 7) / 8 + 1);
    EXPECT(cand_width(282000, 3542, 30, ldc, L) == (285542 + 7) / 8 + 1);
    EXPECT(cand_width(0, 3542, 30, 100, L) == 100);   // (never past the row's pitch)
    // the bytes: h + pre + sel + cand per row (3,542 rows after layer 20: ~297 MB, not the 464 MB of full cand rows)
    const int w = cand_width(0, 3542, 21, ldc, L);
    const size_t b = rows_bytes(3542, w, L);
    EXPECT(b == (size_t)3542 * (4 * 5120 * 4 + 16 + 512 * 4 + w));
    EXPECT(rows_bytes(0, w, L) == 0);
    const RowsAt at = rows_at(3542, w, L);
    EXPECT(at.h == 0 && at.pre == (size_t)3542 * 4 * 5120 * 4 && at.sel == at.pre + 3542 * 16 && at.cand == at.sel + (size_t)3542 * 2048);
    EXPECT(at.end == b);
}

static void test_resume() {
    // the prefill buffers again, big enough for the rows kept: continue; else rebuild the state without cuts
    EXPECT(resume_mode(true, 3542, 3542) == Resume::kContinue);
    EXPECT(resume_mode(true, 3542, 10240) == Resume::kContinue);
    EXPECT(resume_mode(false, 3542, 10240) == Resume::kLost);   // (the band is lost, -8; no refill)
    EXPECT(resume_mode(true, 3542, 8) == Resume::kLost);
}

int main() {
    test_plan();
    test_cost_for_lane();
    test_lane_per_layer();
    test_env_ms();
    test_forced_cuts();
    test_header();
    test_rows();
    test_resume();
    if (fails) {
        fprintf(stderr, "dsv4_pfband_unit: %d failure(s)\n", fails);
        return 1;
    }
    printf("dsv4_pfband_unit: all passed\n");
    return 0;
}
