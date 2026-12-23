#pragma once
// [dsv4-vision] DeepSeek-V4.1 image input: the host rules, CPU only (no CUDA; unit test tests/dsv4_vision_plan_unit.cpp).
//
// A picture enters a prompt as a span of image tokens (DeepSeek's inference/image_processor.py):
//     [IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]        n_h * (n_w + 1) + 2 tokens
// every position carrying the same token id (vision.json's image_token_id). n_h x n_w is the aligner's grid: the
// picture's patch grid merged merge x merge (rounded up). The engine replaces the embedding row of each span position
// (the vision tower's rows, three learned marker rows) and treats the span's rows apart in three places, as the
// reference does (inference/model.py):
//   - the MoE router uses the image bias (the checkpoint's gate.bias_vl) on them;
//   - the Engram gate adds nothing on them, and no n-gram spans one (engram.py: the look-back stops at a dead token);
//   - (the drafter never sees them: drafts are text).
// Nothing here knows a model's sizes: the geometry is the vision container's config (Geo).
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dsv4vis {

// ---------------------------------------------------------------- geometry
struct Geo {   // vision.json "config" (+ out: the aligner's output width, from its weights)
    int layers = 0, dim = 0, heads = 0, inter = 0, patch = 0, merge = 0, out = 0;
    int max_tokens = 0, min_pixels = 0, image_token = -1;
    float theta = 10000.f, eps = 1e-6f;
};
inline int span_tokens(int n_h, int n_w) { return n_h * (n_w + 1) + 2; }
// the most aligner cells a picture can have within max_tokens, and the most patches (the tower's buffer sizes)
inline int max_cells(const Geo& g) {
    int cells = 0;
    for (int h = 1; h <= g.max_tokens - 2; h++) {
        const int w = (g.max_tokens - 2) / h - 1;
        if (w >= 1) cells = std::max(cells, h * w);
    }
    return cells;
}
inline int max_patches(const Geo& g) { return max_cells(g) * g.merge * g.merge; }
// a picture of width x height pixels -> its aligner grid; "" = fine, else why the picture is refused
inline std::string grid_of(const Geo& g, int width, int height, int* n_h, int* n_w) {
    if (g.patch <= 0 || g.merge <= 0) return "the vision config has no patch size";
    if (width <= 0 || height <= 0 || width % g.patch != 0 || height % g.patch != 0)
        return "a picture of " + std::to_string(width) + " x " + std::to_string(height) +
               " pixels (both sides must be positive multiples of " + std::to_string(g.patch) + ")";
    const long gh = height / g.patch, gw = width / g.patch;
    const long nh = (gh + g.merge - 1) / g.merge, nw = (gw + g.merge - 1) / g.merge;
    if (nh * (nw + 1) + 2 > g.max_tokens)
        return "a picture of " + std::to_string(width) + " x " + std::to_string(height) + " pixels is " +
               std::to_string(nh * (nw + 1) + 2) + " image tokens, more than " + std::to_string(g.max_tokens);
    *n_h = (int)nh;
    *n_w = (int)nw;
    return "";
}

// ---------------------------------------------------------------- spans
struct Span {
    int start = 0, n_h = 0, n_w = 0;
    int total() const { return span_tokens(n_h, n_w); }
    int end() const { return start + total(); }
};
// what a span position holds: an aligner row (>= 0, reading order) or one of the three marker rows
enum RowKind { ROW_TEXT = -1, ROW_START = -2, ROW_NEWLINE = -3, ROW_END = -4 };
inline int row_kind(const Span& s, int pos) {
    if (pos < s.start || pos >= s.end()) return ROW_TEXT;
    int r = pos - s.start;
    if (r == 0) return ROW_START;
    if (r == s.total() - 1) return ROW_END;
    r -= 1;
    const int row = r / (s.n_w + 1), col = r % (s.n_w + 1);
    return col < s.n_w ? row * s.n_w + col : ROW_NEWLINE;
}
// the span covering pos (spans ascending, never overlapping), -1 = none (text)
template <class S>
inline int span_at(const std::vector<S>& sp, int pos) {
    int lo = 0, hi = (int)sp.size();
    while (lo < hi) {   // the last span starting at or before pos
        const int mid = (lo + hi) / 2;
        if (sp[mid].start <= pos) lo = mid + 1;
        else hi = mid;
    }
    return lo > 0 && pos < sp[lo - 1].start + span_tokens(sp[lo - 1].n_h, sp[lo - 1].n_w) ? lo - 1 : -1;
}
inline int span_at(std::initializer_list<Span> sp, int pos) { return span_at(std::vector<Span>(sp), pos); }
// may s follow the spans of sp (ascending, no overlap, a real grid)
template <class S>
inline bool span_fits(const std::vector<S>& sp, const Span& s) {
    if (s.start < 0 || s.n_h < 1 || s.n_w < 1) return false;
    return sp.empty() || sp.back().start + span_tokens(sp.back().n_h, sp.back().n_w) <= s.start;
}
inline bool span_fits(std::initializer_list<Span> sp, const Span& s) { return span_fits(std::vector<Span>(sp), s); }
// the image rows of the chunk [s, s + n): ascending ranges (first chunk row, rows). The prefill router launches the
// text bias on every row and the image bias again on each of these ranges; the Engram mask is their union.
template <class S>
inline void image_ranges(const std::vector<S>& sp, int s, int n, std::vector<std::pair<int, int>>& out) {
    out.clear();
    for (const S& x : sp) {
        const int a = std::max(s, x.start), b = std::min(s + n, x.start + span_tokens(x.n_h, x.n_w));
        if (a < b) out.push_back({a - s, b - a});
    }
}
inline void image_ranges(std::initializer_list<Span> sp, int s, int n, std::vector<std::pair<int, int>>& out) {
    image_ranges(std::vector<Span>(sp), s, n, out);
}
// mask [n]: 1 = an image row of the chunk [s, s + n); false = none (mask all 0)
template <class S>
inline bool image_mask(const std::vector<S>& sp, int s, int n, uint8_t* mask) {
    memset(mask, 0, (size_t)std::max(0, n));
    bool any = false;
    for (const S& x : sp) {
        const int a = std::max(s, x.start), b = std::min(s + n, x.start + span_tokens(x.n_h, x.n_w));
        if (a < b) {
            memset(mask + (a - s), 1, (size_t)(b - a));
            any = true;
        }
    }
    return any;
}
inline bool image_mask(std::initializer_list<Span> sp, int s, int n, uint8_t* mask) {
    return image_mask(std::vector<Span>(sp), s, n, mask);
}

// a prefill pass of at most n rows starting at pos that is all image rows or all text rows: its row count (>= 1 for
// n >= 1), *vl = it is the image kind. Passes of a few rows run on the decode path, whose router takes one bias for the
// whole pass: the prefill cuts such a pass where a span starts or ends.
template <class S>
inline int small_pass(const std::vector<S>& sp, int pos, int n, bool* vl) {
    const int i = span_at(sp, pos);
    if (i >= 0) {   // inside a span: up to its end
        *vl = true;
        return std::min(n, sp[i].start + span_tokens(sp[i].n_h, sp[i].n_w) - pos);
    }
    *vl = false;
    int end = pos + n;   // text: up to the next span's start
    for (const S& x : sp)
        if (x.start > pos) {
            end = std::min(end, x.start);
            break;
        }
    return end - pos;
}
inline int small_pass(std::initializer_list<Span> sp, int pos, int n, bool* vl) {
    return small_pass(std::vector<Span>(sp), pos, n, vl);
}

// the prefill's rule for its next pass at pos (what prefill() calls): a chunk of more than maxr rows runs as it is (its
// router and Engram gate work per row); a pass of <= maxr rows of a sequence with pictures is cut by small_pass
template <class S>
inline int prefill_pass(const std::vector<S>& sp, int pos, int n, int maxr, bool* vl) {
    *vl = false;
    return n > maxr || sp.empty() ? n : small_pass(sp, pos, n, vl);
}
inline int prefill_pass(std::initializer_list<Span> sp, int pos, int n, int maxr, bool* vl) {
    return prefill_pass(std::vector<Span>(sp), pos, n, maxr, vl);
}

// ---------------------------------------------------------------- the routing bias of a row
// The router launches of the prefill chunk [s, s + n), in order (a later one overwrites the rows it covers): every row
// with the text bias, then each image range again with the image bias. have_vl false (a model without an image bias):
// the first launch only. The engine runs one k_route per entry (dsv4.cu route_rows), so the router kernel is unchanged.
struct RouteLaunch {
    int r0, nr;   // first chunk row, rows
    bool vl;      // the image bias
};
template <class S>
inline void route_launches(const std::vector<S>& sp, int s, int n, bool have_vl, std::vector<RouteLaunch>& out) {
    out.clear();
    out.push_back({0, n, false});
    if (!have_vl) return;
    std::vector<std::pair<int, int>> rg;
    image_ranges(sp, s, n, rg);
    for (const auto& r : rg) out.push_back({r.first, r.second, true});
}
inline void route_launches(std::initializer_list<Span> sp, int s, int n, bool have_vl, std::vector<RouteLaunch>& out) {
    route_launches(std::vector<Span>(sp), s, n, have_vl, out);
}
// the bias of a whole pass (the decode path's router takes one): the image bias for an image pass, when the model has one
template <class T>
inline const T* pick_bias(bool image_pass, const T* text, const T* vl) {
    return image_pass && vl != nullptr ? vl : text;
}

// ---------------------------------------------------------------- the Engram gate of a pass
// What the gate launches for the rows [s, s + n): every row (text), none (every row is an image row: the reference's
// masked gate adds nothing), or the rows mask [n] leaves (1 = an image row). mask is always written.
enum EgGate { EG_ALL = 0, EG_MASKED = 1, EG_NONE = 2 };
template <class S>
inline EgGate eg_gate_plan(const std::vector<S>& sp, int s, int n, uint8_t* mask) {
    if (!image_mask(sp, s, n, mask)) return EG_ALL;
    for (int i = 0; i < n; i++)
        if (!mask[i]) return EG_MASKED;
    return EG_NONE;
}
inline EgGate eg_gate_plan(std::initializer_list<Span> sp, int s, int n, uint8_t* mask) {
    return eg_gate_plan(std::vector<Span>(sp), s, n, mask);
}

// ---------------------------------------------------------------- the tower's rows
// BF16 bits: no infinity, no NaN (an exponent of all ones)
inline bool rows_finite(const uint16_t* bf16, size_t n) {
    for (size_t i = 0; i < n; i++)
        if ((bf16[i] & 0x7f80) == 0x7f80) return false;
    return true;
}

// ---------------------------------------------------------------- token id guards
// an id at or above the vocabulary (or negative) never indexes a token table (embedding, Engram map)
inline bool tok_ok(int id, int vocab) { return id >= 0 && id < vocab; }
inline bool ids_ok(const int* ids, int n, int vocab) {
    for (int i = 0; i < n; i++)
        if (!tok_ok(ids[i], vocab)) return false;
    return true;
}

// ---------------------------------------------------------------- Engram: the n-gram look-back
struct EgCut {
    const int32_t* tmap;   // [vocab] compressed ids
    int vocab;
    int64_t pad;           // the id of a position the look-back does not reach
};
// the compressed ids tk[0..3] of position i and the three before it. The look-back stops at the sequence start and at
// a dead position (inside an image span; an id outside the vocabulary): that position and everything before it read
// as pad. Returns true when position i itself is dead: its row is masked (the Engram gate adds nothing there).
// Without spans and with ids inside the vocabulary this is the plain rule (tmap of the last four tokens).
template <class S>
inline bool eg_lookback(const EgCut& c, const int* toks, int i, const std::vector<S>& sp, int64_t tk[4]) {
    bool blocked = false, dead0 = false;
    for (int sh = 0; sh < 4; sh++) {
        const int p = i - sh;
        if (!blocked) {
            const bool dead = p >= 0 && (!tok_ok(toks[p], c.vocab) || (!sp.empty() && span_at(sp, p) >= 0));
            if (dead && sh == 0) dead0 = true;
            blocked = p < 0 || dead;
        }
        tk[sh] = blocked ? c.pad : (int64_t)c.tmap[toks[p]];
    }
    return dead0;
}
inline bool eg_lookback(const EgCut& c, const int* toks, int i, std::initializer_list<Span> sp, int64_t tk[4]) {
    return eg_lookback(c, toks, i, std::vector<Span>(sp), tk);
}

// ---------------------------------------------------------------- picture fingerprints and reuse keys
// A span's token ids say nothing about its picture (every position is the image token, the rows enter at the
// embedding layer): two pictures of one size under the same text have the same ids. A state computed from a prompt
// therefore carries its pictures' fingerprints, and serves another prompt only up to the first picture that differs
// (fingerprints in the reuse keys: upstream PR #159, wannagoxuf).
// The fingerprint is the only thing that tells two pictures apart, in the encoder cache and in the reuse keys, and the
// pixels come from clients: it is a cryptographic hash, the first 128 bits of SHA-256 over the geometry and the pixels
// (a collision cannot be searched for; the server computes the same value once per picture with its own SHA-256).

// SHA-256 (FIPS 180-4), fed in pieces
class Sha256 {
public:
    void update(const void* data, size_t n) {
        const uint8_t* p = (const uint8_t*)data;
        len_ += n;
        if (fill_ > 0) {
            const size_t t = std::min(n, (size_t)64 - fill_);
            memcpy(buf_ + fill_, p, t);
            fill_ += t, p += t, n -= t;
            if (fill_ < 64) return;
            block(buf_);
            fill_ = 0;
        }
        for (; n >= 64; p += 64, n -= 64) block(p);
        if (n > 0) memcpy(buf_, p, n);
        fill_ = n;
    }
    void final(uint8_t out[32]) {
        const uint64_t bits = len_ * 8;
        uint8_t pad[72] = {0x80};
        const size_t np = (fill_ < 56 ? 56 : 120) - fill_;
        for (int i = 0; i < 8; i++) pad[np + i] = (uint8_t)(bits >> (56 - 8 * i));
        update(pad, np + 8);
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 4; j++) out[i * 4 + j] = (uint8_t)(h_[i] >> (24 - 8 * j));
    }

private:
    static uint32_t rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
            0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
            0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
            0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
            0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
    }
    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf_[64] = {};
    size_t fill_ = 0;
    uint64_t len_ = 0;
};

struct ImgFp {   // 128 bits, compared for equality only
    uint64_t a = 0, b = 0;
    bool operator==(const ImgFp& o) const { return a == o.a && b == o.b; }
};
// the fingerprint as its 16 bytes (the digest's first 16) and back
inline ImgFp fp_from(const uint8_t b[16]) {
    ImgFp f;
    memcpy(&f.a, b, 8);
    memcpy(&f.b, b + 8, 8);
    return f;
}
inline void fp_bytes(const ImgFp& f, uint8_t out[16]) {
    memcpy(out, &f.a, 8);
    memcpy(out + 8, &f.b, 8);
}
// the first 16 bytes of SHA-256(width as 4 bytes little endian | height likewise | the nbytes pixel bytes)
inline ImgFp img_fp(int width, int height, const uint8_t* rgb, size_t nbytes) {
    Sha256 h;
    uint8_t g[8];
    for (int i = 0; i < 4; i++) g[i] = (uint8_t)((uint32_t)width >> (8 * i)), g[4 + i] = (uint8_t)((uint32_t)height >> (8 * i));
    h.update(g, 8);
    if (nbytes > 0 && rgb != nullptr) h.update(rgb, nbytes);
    uint8_t d[32];
    h.final(d);
    return fp_from(d);
}
// a picture of a prompt: its span, its fingerprint, the encoder's rows [n_h * n_w][out] (BF16 bits, reading order;
// null while the picture is known by its fingerprint only: enough for a reuse probe, not for a prefill)
struct Pic {
    int start = 0, n_h = 0, n_w = 0;
    ImgFp fp;
    std::shared_ptr<const std::vector<uint16_t>> rows;
    bool same(const Pic& o) const { return start == o.start && n_h == o.n_h && n_w == o.n_w && fp == o.fp; }
};
// the pictures whose spans start within the first k tokens (what a state of k tokens was computed from)
inline std::vector<Pic> pics_cut(const std::vector<Pic>& p, int k) {
    std::vector<Pic> out;
    for (const Pic& x : p)
        if (x.start < k) out.push_back(x);
    return out;
}
// may a state computed from the pictures `have` serve the first k tokens of a prompt whose pictures are `want`? Only
// when the pictures that start below k are the same ones at the same places: a prefix is reusable up to the first
// picture, and beyond it only while the pictures match.
inline bool pics_ok(const std::vector<Pic>& have, const std::vector<Pic>& want, int k) {
    size_t i = 0;
    for (;; i++) {
        const bool a = i < have.size() && have[i].start < k, b = i < want.size() && want[i].start < k;
        if (!a || !b) return a == b;
        if (!have[i].same(want[i])) return false;
    }
}
// the pictures against the prompt ids[0, n) they were registered for: "" = they fit (ascending, no overlap, every span
// position below n carries the image token; whole: every span ends inside the prompt, else the ids are a prompt part
// and a span may run past it; need_rows: every picture has its rows, as a prompt that is fed must), else what is wrong
inline std::string pics_check(const std::vector<Pic>& p, const int* ids, int n, int image_token, bool whole,
                              bool need_rows = false) {
    int last = 0;
    for (size_t i = 0; i < p.size(); i++) {
        const int tot = span_tokens(p[i].n_h, p[i].n_w);
        if (need_rows && !p[i].rows) return "picture " + std::to_string(i) + " was registered without its pixels";
        if (p[i].start < last || p[i].n_h < 1 || p[i].n_w < 1)
            return "picture " + std::to_string(i) + ": its span at " + std::to_string(p[i].start) +
                   " overlaps the one before it or is out of order";
        last = p[i].start + tot;
        if (whole && last > n)
            return "picture " + std::to_string(i) + ": its span [" + std::to_string(p[i].start) + ", " +
                   std::to_string(last) + ") runs past the prompt's " + std::to_string(n) + " tokens";
        for (int q = p[i].start; q < last && q < n; q++)
            if (ids[q] != image_token)
                return "picture " + std::to_string(i) + ": position " + std::to_string(q) + " of its span is token " +
                       std::to_string(ids[q]) + ", not the image token";
    }
    return "";
}

// ---------------------------------------------------------------- the encoder-output cache
// fingerprint -> the tower's rows of that picture, least recently used first out, a byte limit (0 = keep nothing).
// A conversation sends its pictures again with every turn, and an agent often re-sends one: the tower runs once per
// picture while its rows are here or still held by a conversation (held states keep their rows alive; those are found
// again and taken back). Any thread: every call takes the cache's lock (a server encodes a queued request's pictures
// on a worker thread while the thread that drives the engine looks pictures up).
class EncCache {
public:
    using Rows = std::shared_ptr<const std::vector<uint16_t>>;
    std::atomic<long> hits{0}, misses{0};
    explicit EncCache(size_t cap_bytes = 0) : cap_(cap_bytes) {}
    size_t bytes() const {
        std::lock_guard<std::mutex> g(mu_);
        return bytes_;
    }
    size_t entries() const {
        std::lock_guard<std::mutex> g(mu_);
        return lru_.size();
    }
    size_t cap() const { return cap_; }
    // counted false: a look ahead of the prompt (the encode ahead asks whether the rows exist): the entry is made
    // recent and taken back like any use, but it is no hit or miss of a prompt
    Rows find(const ImgFp& fp, bool counted = true) {
        std::lock_guard<std::mutex> g(mu_);
        auto it = map_.find(fp);
        if (it == map_.end()) {
            misses += counted;
            return nullptr;
        }
        Rows r = it->second.weak.lock();
        if (!r) {   // evicted and no conversation holds it any more
            map_.erase(it);
            misses += counted;
            return nullptr;
        }
        hits += counted;
        if (it->second.kept) lru_.splice(lru_.end(), lru_, it->second.pos);   // the most recent
        else keep(it, r);                                                      // alive elsewhere: taken back
        return r;
    }
    // a look that changes nothing: no hit or miss counted, the entry not made recent, rows held elsewhere not taken
    // back (a reuse probe asks whether a picture's rows exist; it is no use of them)
    Rows peek(const ImgFp& fp) const {
        std::lock_guard<std::mutex> g(mu_);
        const auto it = map_.find(fp);
        return it == map_.end() ? nullptr : it->second.weak.lock();
    }
    void put(const ImgFp& fp, const Rows& r) {
        if (!r) return;
        std::lock_guard<std::mutex> g(mu_);
        auto it = map_.find(fp);
        if (it != map_.end()) drop(it);
        else it = map_.emplace(fp, Slot()).first;
        it->second.weak = r;
        keep(it, r);
        if ((n_put_++ & 63) == 63) sweep();
    }

    struct Hash {
        size_t operator()(const ImgFp& f) const { return (size_t)(f.a ^ (f.b * 0x9E3779B97F4A7C15ULL)); }
    };

private:
    struct Slot {
        std::weak_ptr<const std::vector<uint16_t>> weak;
        bool kept = false;
        std::list<std::pair<ImgFp, Rows>>::iterator pos;
    };
    using Map = std::unordered_map<ImgFp, Slot, Hash>;
    static size_t size_of(const Rows& r) { return r->size() * sizeof(uint16_t); }
    void drop(Map::iterator it) {   // out of the kept list (the map entry stays: the rows may live on elsewhere)
        if (!it->second.kept) return;
        bytes_ -= size_of(it->second.pos->second);
        lru_.erase(it->second.pos);
        it->second.kept = false;
    }
    void keep(Map::iterator it, const Rows& r) {
        const size_t b = size_of(r);
        if (b > cap_) return;   // larger than the whole cache: not kept, nothing evicted for it
        while (bytes_ + b > cap_ && !lru_.empty()) drop(map_.find(lru_.front().first));
        lru_.push_back({it->first, r});
        it->second.pos = std::prev(lru_.end());
        it->second.kept = true;
        bytes_ += b;
    }
    void sweep() {   // map entries whose rows are gone
        for (auto it = map_.begin(); it != map_.end();)
            if (!it->second.kept && it->second.weak.expired()) it = map_.erase(it);
            else ++it;
    }
    mutable std::mutex mu_;
    size_t cap_, bytes_ = 0;
    unsigned n_put_ = 0;
    std::list<std::pair<ImgFp, Rows>> lru_;   // front = least recently used
    Map map_;
};

// Rows held for the requests that wait for them. A picture encoded ahead of its prompt must still be there when the
// prompt starts, and for as long as the request is time-sliced with others; the encoder cache alone gives no such
// promise (a burst of other pictures evicts it; a limit of 0 keeps nothing). pin() holds the rows under their
// fingerprint, counted per holder; unpin() lets one holder go. While held, EncCache::find gives the rows back whatever
// the cache kept (it tracks rows that are alive elsewhere). max_bytes bounds what all pins hold together: a pin over it
// is refused (the rows then live by the cache's rules, as without pins), except when nothing is held. Any thread.
class EncPins {
public:
    using Rows = EncCache::Rows;
    std::atomic<long> refused{0};
    explicit EncPins(size_t max_bytes) : max_(max_bytes) {}
    bool pin(const ImgFp& fp, const Rows& r) {
        if (!r) return false;
        std::lock_guard<std::mutex> g(mu_);
        auto it = m_.find(fp);
        if (it != m_.end()) {
            it->second.n++;
            return true;
        }
        const size_t b = r->size() * sizeof(uint16_t);
        if (max_ == 0 || (bytes_ + b > max_ && !m_.empty())) {
            refused++;
            return false;
        }
        m_.emplace(fp, Held{r, 1});
        bytes_ += b;
        return true;
    }
    bool unpin(const ImgFp& fp) {   // false: not held
        Rows last;                  // (the rows are freed after the lock is given back)
        std::lock_guard<std::mutex> g(mu_);
        auto it = m_.find(fp);
        if (it == m_.end()) return false;
        if (--it->second.n > 0) return true;
        bytes_ -= it->second.rows->size() * sizeof(uint16_t);
        last = std::move(it->second.rows);
        m_.erase(it);
        return true;
    }
    size_t bytes() const {
        std::lock_guard<std::mutex> g(mu_);
        return bytes_;
    }
    size_t count() const {
        std::lock_guard<std::mutex> g(mu_);
        return m_.size();
    }
    size_t max_bytes() const { return max_; }

private:
    struct Held {
        Rows rows;
        int n;
    };
    mutable std::mutex mu_;
    size_t max_, bytes_ = 0;
    std::unordered_map<ImgFp, Held, EncCache::Hash> m_;
};

// One encode per picture however many threads ask for it. get(): the cached rows; else the rows of an encode of the
// same fingerprint that another thread is running (waited for); else `encode` runs here, with no lock of this class
// held (another picture's encode is not kept waiting by this gate; the tower has its own lock), and its rows go into the
// cache. A failed encode keeps nothing: the callers waiting for it get its reason, the next caller tries again. An
// exception from `encode` passes through after its waiters were told.
class EncOnce {
public:
    using Rows = EncCache::Rows;
    using Encode = std::function<Rows(std::string& err)>;   // null + err: the encode failed
    explicit EncOnce(EncCache& cache) : c_(cache) {}
    enum How { HIT = 0, RAN = 1, WAITED = 2 };   // the rows were cached; `encode` ran in this call; another thread's encode was waited for
    // counted false: the lookup is not a prompt's (EncCache::find)
    Rows get(const ImgFp& fp, const Encode& encode, std::string& err, How* how = nullptr, bool counted = true) {
        if (how) *how = HIT;
        std::shared_ptr<Flight> f;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (Rows r = c_.find(fp, counted)) return r;
            const auto it = fl_.find(fp);
            if (it != fl_.end()) {   // another thread encodes this picture now
                f = it->second;
                if (how) *how = WAITED;
                waiting_++;
                cv_.wait(lk, [&] { return f->done; });
                waiting_--;
                if (!f->rows) err = f->err;
                return f->rows;
            }
            f = std::make_shared<Flight>();
            fl_.emplace(fp, f);
        }
        if (how) *how = RAN;
        Rows r;
        std::string e;
        auto land = [&] {
            {
                std::lock_guard<std::mutex> g(mu_);
                f->rows = r;
                f->err = e;
                f->done = true;
                fl_.erase(fp);
            }
            cv_.notify_all();
        };
        try {
            r = encode(e);
            if (r) c_.put(fp, r);
            else if (e.empty()) e = "the encode returned no rows";
        } catch (...) {
            r.reset();
            e = "the encode threw";
            land();
            throw;
        }
        land();
        if (!r) err = e;
        return r;
    }
    int in_flight() const {   // encodes running now
        std::lock_guard<std::mutex> g(mu_);
        return (int)fl_.size();
    }
    int waiting() const {     // callers waiting for one of them
        std::lock_guard<std::mutex> g(mu_);
        return waiting_;
    }

private:
    struct Flight {
        bool done = false;
        Rows rows;
        std::string err;
    };
    EncCache& c_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    int waiting_ = 0;
    std::unordered_map<ImgFp, std::shared_ptr<Flight>, EncCache::Hash> fl_;
};

}  // namespace dsv4vis
