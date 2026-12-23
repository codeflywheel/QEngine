#pragma once
// [dsv4-pf-band] Banded prefill: the host logic, no CUDA in here (tests/dsv4_pfband_unit.cpp).
//
// A prefill pass of a prompt runs its rows through the 40 layers card by card, and each pass pays a fixed cost of about
// 13-27 ms per layer (the cold experts it streams from host RAM) on top of about 0.01 ms per row and layer. While it runs
// no other request decodes: a 3.5K-token prompt froze a decoding stream for ~2.3 s. Chunks do not help (each chunk
// pays the fixed cost again and runs every layer on every row: the causal cone is lost). A banded pass stops at a layer
// boundary instead and continues in the next call, with nothing computed twice: layers below the cut hold the call's
// rows, layers from the cut up do not, and the rows in flight (the residual streams h, the mHC mix pre, the index
// selection sel, the candidate blocks cand) wait in host RAM while other requests decode.
//
// Here: the band plan (where a pass of n rows is cut for a time budget), the band header a parked sequence's blob
// carries (and the checks that refuse it on another build, another --max-ctx or an inconsistent state), the bytes of
// the rows in flight, and what a continuation does when the prefill buffers cannot be had again.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace dsv4band {

constexpr int kMaxCuts = 8;   // cuts per pass at most (the plan never asks for more bands than kMaxCuts + 1)

// the engine's constants the plan and the blob depend on (dsv4.h / dsv4.cu pass theirs)
struct Layout {
    int nl = 40;          // layers
    int hc = 4;           // mHC streams per row
    int d = 5120;         // model width
    int itopk = 512;      // index selection per row
    int cand_bs = 8;      // positions per candidate block
    int cand_src = 20;    // the layer that writes the candidate blocks (later layers run the cone)
    int ds_t0 = 37;       // the first layer whose input the drafter captures (no cut after it)
};

// the time model of one layer of a prefill pass, in real ms: a fixed cost per layer (the cold experts it streams from
// host RAM; with the CPU expert lane on, also its wait) and a cost per row. The defaults are a fit of whole prefill
// passes (the cone's rows) on 3 x RTX 3090 with host-RAM experts, within 4 % at 1,388-16,534 tokens; DSV4_PFBAND_LAYER_MS
// and DSV4_PFBAND_ROW_MS give another host's in the engine
struct Cost {
    double layer_ms = 27.0;       // fixed per layer whose MoE runs the CPU expert lane
    double row_ms = 0.010;        // per row and layer, likewise
    double layer_ms_off = 13.0;   // the same for a layer without the lane
    double row_ms_off = 0.0094;
    int lane_minn = 1;            // the lane runs for a layer of at least this many rows (the engine's DSV4_CPUPF_MINN)
};
constexpr int kNoLane = 1 << 30;
// the model for the engine's CPU expert lane: on with its rate model above 16 GB/s, for layers of at least minn rows
// (moe_prefill runs the lane only for a call of >= DSV4_CPUPF_MINN rows), else off, where the
// same passes fit 13 ms per layer + 0.0094 ms per row and layer (DSV4_CPUPF_BW=16 within 3 % of off)
inline Cost cost_for_lane(bool lane_on, double lane_gbs, int minn = 1) {
    Cost c;
    c.lane_minn = lane_on && lane_gbs > 16.0 ? std::max(1, minn) : kNoLane;
    return c;
}
// one model for another host (DSV4_PFBAND_LAYER_MS / DSV4_PFBAND_ROW_MS): both halves; a value < 0 = none
inline Cost with_override(Cost c, double layer_ms, double row_ms) {
    if (layer_ms >= 0) c.layer_ms = c.layer_ms_off = layer_ms;
    if (row_ms >= 0) c.row_ms = c.row_ms_off = row_ms;
    return c;
}
// an env value in ms: a finite number >= 0 and nothing after it; false = unset or refused (the default stays)
inline bool parse_ms(const char* s, double* out) {
    if (!s || !*s) return false;
    char* e = nullptr;
    const double v = std::strtod(s, &e);
    if (e == s || *e != 0 || !std::isfinite(v) || v < 0) return false;
    *out = v;
    return true;
}

// rows layer l runs in a pass of n rows (dsv4.cu cone_rows: layers above cand_src run the causal cone)
inline int layer_rows(int l, int n, bool cone, int cone_m, const Layout& L) {
    if (!cone || l <= L.cand_src) return n;
    return std::min(n, 127 * (L.nl - l) + 1 + cone_m);
}
// the modelled ms of layer l in a pass of n rows (its rows decide whether the CPU expert lane runs for it)
inline double layer_ms(int l, int n, bool cone, int cone_m, const Layout& L, const Cost& C) {
    const int r = layer_rows(l, n, cone, cone_m, L);
    return r >= C.lane_minn ? C.layer_ms + C.row_ms * r : C.layer_ms_off + C.row_ms_off * r;
}
// the layers a pass runs: all of them, or 0 .. cand_src for a chunk that stops after layer cand_src's K/V (lo)
inline int layer_end(bool lo, const Layout& L) { return lo ? L.cand_src + 1 : L.nl; }

// a band may run longer than the budget by this share rather than add a band (each band boundary costs the new
// request one yield: a park, a short slice of the others and an unpark)
constexpr double kSlack = 0.2;
// a pass whose modelled time is at most this is never cut, whatever the budget: the decoders' gap it causes is short
// enough as it is, and a cut would only cost the new request a yield (DSV4_PFBAND_MIN_MS in the engine). In real ms:
// the decoders' gap is about the pass + 0.2 s (the switch back and their passes), so 0.6 s keeps it near 0.8 s
constexpr double kMinPassMs = 600.0;

// the band plan of a pass of n rows: the layers before which it stops (ascending; empty = one band). Bands =
// ceil(modelled cost / budget - kSlack), at least 1, at most kMaxCuts + 1; each cut sits at the layer boundary whose
// modelled time from the pass's start is closest to an equal share. Cuts only at layers 1 .. min(end - 1, ds_t0)
// (inside ds_t0 .. nl - 1 the drafter's capture of the pass is half written), strictly increasing. No cut when
// budget_ms <= 0, n < 1, or the whole pass models at min_pass_ms or less
inline std::vector<int> plan(int n, bool cone, bool lo, double budget_ms, int cone_m, const Layout& L, const Cost& C,
                             double min_pass_ms = kMinPassMs) {
    std::vector<int> cuts;
    if (n < 1 || !(budget_ms > 0)) return cuts;
    const int end = layer_end(lo, L);
    std::vector<double> cum((size_t)end + 1, 0.0);   // cum[l]: modelled ms of layers 0 .. l - 1
    for (int l = 0; l < end; l++) cum[(size_t)l + 1] = cum[(size_t)l] + layer_ms(l, n, cone, cone_m, L, C);
    const double total = cum[(size_t)end];
    if (total <= min_pass_ms) return cuts;
    const int nb = std::min(kMaxCuts + 1, std::max(1, (int)std::ceil(total / budget_ms - kSlack)));
    const int hi = std::min(end - 1, L.ds_t0);
    int prev = 0;
    for (int j = 1; j < nb; j++) {
        const double target = total * j / nb;
        int best = -1;
        for (int l = prev + 1; l <= hi; l++)
            if (best < 0 || std::fabs(cum[(size_t)l] - target) < std::fabs(cum[(size_t)best] - target)) best = l;
        if (best < 0) break;   // (no layer left for another cut)
        cuts.push_back(best);
        prev = best;
    }
    return cuts;
}
// the modelled ms of layers [l0, l1) of a pass of n rows (the engine logs it beside the measured time of each band)
inline double band_ms(int l0, int l1, int n, bool cone, int cone_m, const Layout& L, const Cost& C) {
    double t = 0;
    for (int l = l0; l < l1; l++) t += layer_ms(l, n, cone, cone_m, L, C);
    return t;
}

// DSV4_PFBAND_CUTS (tests): "l1,l2,..." = these cuts instead of the plan's, for every pass of a call with a budget;
// kept: the layers inside 1 .. min(end - 1, ds_t0), ascending, without repeats, at most kMaxCuts; empty = unset/none
inline std::vector<int> parse_cuts(const char* s, bool lo, const Layout& L) {
    std::vector<int> v;
    if (!s) return v;
    const int hi = std::min(layer_end(lo, L) - 1, L.ds_t0);
    for (const char* p = s; *p;) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) {
            p++;
            continue;
        }
        if (x >= 1 && x <= hi) v.push_back((int)x);
        p = e;
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    if (v.size() > (size_t)kMaxCuts) v.resize(kMaxCuts);
    return v;
}
// a call may be banded only while the held part of its sequence (the positions before it) is at most max_held: a band
// that is lost (Resume::kLost, its parked K/V dropped under memory pressure) loses that part with it, which costs
// about its own prefill time again (DSV4_PFBAND_MAX_HELD in the engine; 0 = no limit)
constexpr int kMaxHeld = 65536;
inline bool may_band(int held, int max_held) { return max_held <= 0 || held <= max_held; }

// candidate-block bytes per row a band keeps: none before layer cand_src has written them (a cut at or below it),
// else the blocks the pass's positions can reach (the kernels read nbk = ceil(compressed rows / cand_bs) <= ceil((s +
// n) / cand_bs) of the ldc a row has)
inline int cand_width(int s, int n, int cut, int ldc, const Layout& L) {
    if (cut <= L.cand_src) return 0;
    return std::min(ldc, (s + n + L.cand_bs - 1) / L.cand_bs + 1);
}
// bytes of the rows in flight: m rows of h (hc x d floats), pre (hc floats), sel (itopk ints) and cand (candw bytes)
inline size_t rows_bytes(int m, int candw, const Layout& L) {
    if (m <= 0) return 0;
    return (size_t)m * ((size_t)L.hc * L.d * 4 + (size_t)L.hc * 4 + (size_t)L.itopk * 4 + (size_t)std::max(0, candw));
}
// the offsets of the four pieces inside the rows buffer (h, pre, sel, cand)
struct RowsAt {
    size_t h = 0, pre = 0, sel = 0, cand = 0, end = 0;
};
inline RowsAt rows_at(int m, int candw, const Layout& L) {
    RowsAt r;
    const size_t M = (size_t)std::max(0, m);
    r.pre = r.h + M * L.hc * L.d * 4;
    r.sel = r.pre + M * L.hc * 4;
    r.cand = r.sel + M * L.itopk * 4;
    r.end = r.cand + M * (size_t)std::max(0, candw);
    return r;
}

// the band header: after the sequence header in the blob of a sequence parked with a prefill call in flight. The
// sequence holds positions [0, s) complete; the pass of positions [s, s + n) has run layers 0 .. l - 1 (their K/V, the
// compressed rows of their sources) and continues at layer l with the m = n - a rows the card held (positions s + a ..)
struct Hdr {
    uint32_t magic = 0x444e4250u;   // "PBND"
    uint32_t sig = 0;               // layout_sig of the build that wrote it
    long long rows = 0;             // rows_bytes(n - a, candw)
    int maxctx = 0;                 // the engine's --max-ctx (the candidate rows' pitch, the context buffers)
    int s = 0, n = 0;               // the pass's positions [s, s + n)
    int l = 0;                      // the next layer to run
    int a = 0;                      // rows the cone dropped so far
    int selk = 0;                   // the index selection's width (the last index layer's k)
    int lo = 0;                     // the pass stops after layer cand_src's K/V ([dsv4-ctx2-xcone])
    int vl = 0;                     // [dsv4-vision] the pass's routers take the image bias
    int snap_req = -1;              // [dsv4-srv-pesnap] the prompt-end snapshot the call takes (-1 none)
    int snap_got[4] = {};           // its tail rows taken so far, per compressor source
    int candw = 0;                  // candidate bytes per row kept (cand_width)
    int ncut = 0;                   // the rest of the plan: cuts[0 .. ncut - 1], all > l
    int cuts[kMaxCuts] = {};
    int pad = 0;                    // (explicit: the header is copied into the blob byte for byte, no padding bytes)
};
static_assert(std::has_unique_object_representations_v<Hdr>, "dsv4band::Hdr: no padding bytes");

// the build's signature for a band state: a blob holds rows laid out by these constants, the header's version and
// the header's own size
inline uint32_t layout_sig(const Layout& L, uint32_t ver) {
    uint32_t h = 2166136261u;
    const int v[] = {L.nl, L.hc, L.d, L.itopk, L.cand_bs, L.cand_src, L.ds_t0, (int)ver, (int)sizeof(Hdr), kMaxCuts};
    for (int x : v) {
        for (int b = 0; b < 4; b++) {
            h ^= (uint32_t)((x >> (8 * b)) & 0xff);
            h *= 16777619u;
        }
    }
    return h;
}


// the header of a band state is this build's and fits the sequence it travels with (pos = the sequence's complete
// positions, ntok = its tokens: the pass's own are already in them); max_rows = the engine's chunk (its prefill buffers)
inline bool valid(const Hdr& h, uint32_t sig, int maxctx, int pos, int ntok, int max_rows, const Layout& L) {
    if (h.magic != Hdr().magic || h.sig != sig || h.maxctx != maxctx) return false;
    if (h.s != pos || h.n < 1 || h.n > max_rows || pos < 0 || (long long)pos + h.n != ntok || ntok > maxctx) return false;
    if (h.l < 1 || h.l >= layer_end(h.lo != 0, L) || h.l > L.ds_t0) return false;
    if (h.a < 0 || h.a >= h.n || (h.a > 0 && h.l <= L.cand_src)) return false;   // (the cone drops rows above cand_src only)
    if (h.selk < 0 || h.selk > L.itopk || (h.lo != 0 && h.lo != 1) || (h.vl != 0 && h.vl != 1)) return false;
    // (the prompt-end snapshot may lie past this pass: in a later chunk of the same call)
    if (h.snap_req != -1 && (h.snap_req < 1 || h.snap_req < pos || h.snap_req > maxctx)) return false;
    for (int g : h.snap_got)
        if (g != 0 && g != 1) return false;
    const int ldc = maxctx / L.cand_bs + 1;
    if (h.candw != cand_width(h.s, h.n, h.l, ldc, L)) return false;
    if (h.ncut < 0 || h.ncut > kMaxCuts) return false;
    for (int i = 0, p = h.l; i < h.ncut; p = h.cuts[i++])
        if (h.cuts[i] <= p || h.cuts[i] > std::min(layer_end(h.lo != 0, L) - 1, L.ds_t0)) return false;
    return h.rows == (long long)rows_bytes(h.n - h.a, h.candw, L);
}

// what a continuation does when it cannot take the prefill buffers again (the workspace borrow refused: an expert in
// the borrowable tail cannot be evicted, e.g. its host copy was dropped under memory pressure meanwhile, or a card has
// no chunk buffers): the rows in flight have no place to go, so the band is lost (-8: the caller starts the prompt
// again; a rebuild in rows of MAXR took minutes for a long held part)
enum class Resume { kContinue, kLost };
inline Resume resume_mode(bool chunk_buffers, int rows_kept, int rows_fit) {
    return chunk_buffers && rows_kept <= rows_fit ? Resume::kContinue : Resume::kLost;
}

}  // namespace dsv4band
