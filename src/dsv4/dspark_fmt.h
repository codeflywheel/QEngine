#pragma once
// [dsv4-dspark-iq] The DSpark drafter container (<stem>.json + <stem>.bin; gguf_model.h gm_dspark) without CUDA: the
// size rule of every dtype it may hold, the checks of one index entry against the .bin, the choice of the file stem,
// the cache keys, the routed experts' format, the two flags --dspark-iq / --dspark-name, and dsp_setup: everything
// gguf_model.h decides about a drafter folder at start, in one call. Used by gguf_model.h and the two argument
// parsers; tested by tests/dspark_fmt_unit.cpp (plain g++).
//
// Routed experts may be MXFP4 (converted once to cb3, gm_draft_cb3) or GGUF i-quants (IQ2_XXS, IQ2_S, IQ3_XXS,
// IQ3_S: the types the host decoder gguf_iq.h and the kernel k_moe_gq2 know; not IQ1_S / IQ1_M / the _XS types). The
// i-quant path (native experts in VRAM, gg_moe_launch_q2) is opt-in: --dspark-iq 1. Without it an i-quant drafter
// stops the start while DSpark is on; with DSpark off no drafter problem stops the start (one warning, not registered).
//
// Cache: the folder key is v2.4.0's (dsp_dir_key: no folder moves, whatever the flags say). A drafter's own derived
// file carries the drafter's key in its name (draft_cb3-<key>.bin), so two drafters never share one.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "../json.h"

namespace dsv4 {

// i-quant matrix-format code of a ggml type name: dsv4.h XFmt (4 IQ2_XXS, 5 IQ3_XXS, 6 IQ2_S, 7 IQ3_S); 0 = none
inline int dsp_iq_code(const std::string& dt) {
    return dt == "IQ2_XXS" ? 4 : dt == "IQ3_XXS" ? 5 : dt == "IQ2_S" ? 6 : dt == "IQ3_S" ? 7 : 0;
}
// (block values, block bytes) of a container dtype; false for an unknown one
inline bool dsp_dtype_block(const std::string& dt, size_t* bw, size_t* bb) {
    struct R { const char* n; size_t w, b; };
    static const R rs[] = {{"F32", 1, 4},       {"BF16", 1, 2},       {"Q8_0", 32, 34},    {"MXFP4", 32, 17},
                           {"IQ2_XXS", 256, 66}, {"IQ3_XXS", 256, 98}, {"IQ2_S", 256, 82}, {"IQ3_S", 256, 110}};
    for (const R& r : rs)
        if (dt == r.n) { *bw = r.w; *bb = r.b; return true; }
    return false;
}
// the size rule: bytes of ne values; false (nb = 0) for an unknown dtype or a count that is not whole blocks
inline bool dsp_dtype_bytes(const std::string& dt, size_t ne, size_t* nb) {
    size_t bw = 0, bb = 0;
    *nb = 0;
    if (!dsp_dtype_block(dt, &bw, &bb) || ne % bw) return false;
    *nb = ne / bw * bb;
    return true;
}

// one entry of the index: [name, dtype, offset, bytes, shape (outermost first)]
struct DspEntry {
    std::string name, dtype;
    long long off = 0, nb = 0;
    std::vector<long long> shape;
};
// routed expert matrix of an entry name (mtp.<stage>.ffn.experts.<e>.w1|w3|w2.weight): 0 w1, 1 w3, 2 w2; -1 = other
inline int dsp_expert_mat(const std::string& n) {
    const size_t p = n.find(".ffn.experts.");
    if (p == std::string::npos || n.size() < 10) return -1;
    const std::string tail = n.substr(n.size() - 10);   // ".wX.weight"
    return tail == ".w1.weight" ? 0 : tail == ".w3.weight" ? 1 : tail == ".w2.weight" ? 2 : -1;
}
constexpr size_t DSP_MAX_VALUES = (size_t)1 << 56;   // values of one tensor (far above any file; keeps the byte count in 64 bits)
// checks of one entry against the .bin (bsize bytes): known dtype, a value count that fits, whole blocks per row,
// bytes = the size rule, inside the file, and a routed expert's shape ([inter][d] for w1 / w3, [d][inter] for w2).
// "" = fine
inline std::string dsp_check_entry(const DspEntry& t, size_t bsize, long long d, long long inter, const std::string& what) {
    const std::string at = what + ": " + t.name + " " + t.dtype;
    char b[320];
    size_t bw = 0, bb = 0;
    if (!dsp_dtype_block(t.dtype, &bw, &bb)) {
        if (t.dtype.compare(0, 2, "IQ") == 0)
            return what + ": " + t.name + ": " + t.dtype + " is not supported (a drafter's i-quants: IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S)";
        return at + ": unknown dtype (F32, BF16, Q8_0, MXFP4, IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S)";
    }
    size_t ne = 1;   // (an empty shape = one value, as before)
    for (long long s : t.shape)
        if (s < 0) return at + ": a negative dimension";
    for (long long s : t.shape) {   // (the product must not wrap around: 2^32 x 2^32 would read as 0 values)
        if (s && ne > DSP_MAX_VALUES / (size_t)s) return at + ": too many values (a shape of more than 2^56)";
        ne *= (size_t)s;
    }
    if (!t.shape.empty() && (size_t)t.shape.back() % bw) {
        snprintf(b, sizeof b, ": rows of %lld values are not whole %zu-value blocks", t.shape.back(), bw);
        return at + b;
    }
    const int m = dsp_expert_mat(t.name);
    if (m >= 0) {
        const long long N = m == 2 ? d : inter, K = m == 2 ? inter : d;
        if (t.shape.size() != 2 || t.shape[0] != N || t.shape[1] != K) {
            snprintf(b, sizeof b, ": shape %s, [%lld, %lld] expected", t.shape.size() == 2 ? "of another size" : "not 2-d",
                     N, K);
            return at + b;
        }
    }
    size_t want = 0;
    dsp_dtype_bytes(t.dtype, ne, &want);
    if (t.off < 0 || t.nb < 0 || (size_t)t.nb != want) {
        snprintf(b, sizeof b, ": %lld bytes for %zu values (%zu expected)", t.nb, ne, want);
        return at + b;
    }
    if ((size_t)t.off > bsize || (size_t)t.nb > bsize - (size_t)t.off) {
        snprintf(b, sizeof b, ": bytes %lld .. %lld past the end of the .bin (%zu bytes; partial download?)", t.off,
                 t.off + t.nb, bsize);
        return at + b;
    }
    return "";
}

// the routed experts' dtypes (w1, w3, w2), one each for every expert of every stage; "" = fine
struct DspExperts {
    int n = 0;                 // expert matrices seen
    long long off = -1;        // the lowest offset of one (a sample point of the drafter's key); -1 = none
    std::string dt[3];         // w1, w3, w2
};
inline std::string dsp_expert_types(const std::vector<DspEntry>& ts, DspExperts* x) {
    *x = DspExperts();
    for (const DspEntry& t : ts) {
        const int m = dsp_expert_mat(t.name);
        if (m < 0) continue;
        if (x->dt[m].empty()) x->dt[m] = t.dtype;
        else if (x->dt[m] != t.dtype)
            return "drafter experts: " + t.name + " is " + t.dtype + ", the other " + (m == 0 ? "w1" : m == 1 ? "w3" : "w2") +
                   " matrices " + x->dt[m] + " (one type per matrix kind expected)";
        if (x->off < 0 || t.off < x->off) x->off = t.off;
        x->n++;
    }
    return "";
}
// the line for a drafter that cannot be used while DSpark is off: the start goes on without it
inline std::string dsp_off_warning(const std::string& why) {
    return "warning: " + why + " (DSpark off: the drafter is not registered)";
}
// what the loader does with the routed experts. iq = --dspark-iq, on = DSpark on (--dspark 1)
struct DspIqPlan {
    bool native = false;       // run them natively as i-quants (code[] = the matrix formats of w1, w3, w2)
    bool skip = false;         // DSpark off and the experts are not MXFP4: the drafter is not registered
    int code[3] = {0, 0, 0};
    std::string err, note;     // err: stop the start (with DSpark on); note: a line for the log
};
inline DspIqPlan dsp_iq_plan(const DspExperts& x, int iq, int on, const std::string& what) {
    DspIqPlan p;
    int niq = 0, nmx = 0;
    for (int m = 0; m < 3; m++) {
        p.code[m] = dsp_iq_code(x.dt[m]);
        niq += p.code[m] != 0;
        nmx += x.dt[m] == "MXFP4";
    }
    if (niq == 0 && (nmx == 3 || x.n == 0)) {   // MXFP4 (or no routed experts: the caller's own check)
        if (iq)
            p.note = what + ": --dspark-iq 1, but the routed experts are MXFP4: the cb3 drafter path runs (an i-quant "
                            "drafter is read when it is named: --dspark-name <stem>)";
        for (int& c : p.code) c = 0;
        return p;
    }
    std::string bad;   // a drafter no flag makes usable
    if (niq != 3)
        bad = what + ": routed experts w1 " + x.dt[0] + ", w3 " + x.dt[1] + ", w2 " + x.dt[2] +
              ": all MXFP4 or all i-quants (IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S) expected";
    else if (p.code[0] != p.code[1])
        bad = what + ": routed experts w1 " + x.dt[0] + " and w3 " + x.dt[1] + " differ (the gate / up kernel takes one type)";
    if (!on) {   // DSpark off: nothing aborts on the drafter's experts, nothing of it is registered
        p.skip = true;
        p.note = !bad.empty() ? dsp_off_warning(bad) : what + ": DSpark off; the drafter (" + x.dt[0] + " experts) is not registered";
        for (int& c : p.code) c = 0;
        return p;
    }
    if (bad.empty() && !iq)
        bad = what + ": the routed experts are " + x.dt[0] + (x.dt[2] != x.dt[0] ? " / " + x.dt[2] : std::string()) +
              "; the native i-quant drafter is opt-in: start with --dspark-iq 1 (or turn DSpark off: --dspark 0 / --no-dspark)";
    if (!bad.empty()) {
        p.err = bad;
        for (int& c : p.code) c = 0;
        return p;
    }
    p.native = true;
    return p;
}

// --dspark-name: a bare file stem in the drafter dir (no '/', not "." / "..", no ".json" / ".bin"). "" = fine
inline std::string dsp_stem_check(const std::string& s) {
    if (s.empty()) return "--dspark-name: an empty stem";
    if (s.find('/') != std::string::npos || s == "." || s == "..")
        return "--dspark-name " + s + ": a file stem in the drafter dir (no path), e.g. dspark-xs2";
    for (const char* x : {".json", ".bin"}) {
        const std::string e = x;
        if (s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0)
            return "--dspark-name " + s + ": the stem without " + e + " (both <stem>.json and <stem>.bin are read)";
    }
    return "";
}
// --dspark-iq: 0 or 1. "" = fine
inline std::string dsp_parse_iq(const std::string& v, int* out) {
    if (v != "0" && v != "1") return "--dspark-iq: 0 or 1 (1 = run a drafter's i-quant experts natively)";
    *out = v == "1";
    return "";
}

inline bool dsp_is_file(const std::string& p) {
    struct stat sb;
    return stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode);
}
// the container in dir: <stem>.json + <stem>.bin when stem (--dspark-name) is set (an explicit name always wins, also
// over a dspark.* beside it), else dspark.json + dspark.bin when both are there (as before). 1 = found (jp, bp set),
// 0 = none, -1 = the named stem is incomplete or invalid (err). No directory scan and no fallback: a drafter is only
// ever used by one of those two names
inline int dsp_resolve(const std::string& dir, const std::string& stem, std::string* jp, std::string* bp, std::string* err) {
    err->clear();
    if (stem.empty()) {
        const std::string pj = dir + "/dspark.json", pb = dir + "/dspark.bin";
        if (!dsp_is_file(pj) || !dsp_is_file(pb)) return 0;
        *jp = pj;
        *bp = pb;
        return 1;
    }
    if (!(*err = dsp_stem_check(stem)).empty()) return -1;
    const std::string sj = dir + "/" + stem + ".json", sb = dir + "/" + stem + ".bin";
    const bool hj = dsp_is_file(sj), hb = dsp_is_file(sb);
    if (!hj || !hb) {
        *err = "--dspark-name " + stem + ": " + (hj ? sb : hb ? sj : sj + " and " + sb) + " not found (both are needed)";
        return -1;
    }
    *jp = sj;
    *bp = sb;
    return 1;
}

inline uint64_t dsp_fnv(uint64_t h, const void* p, size_t n) {   // FNV-1a 64, as gguf_model.h gm_fnv
    for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
    return h;
}
// the drafter's part of the cache FOLDER key, exactly as v2.4.0 computed it: the size of <dir>/dspark.bin when that
// file exists, nothing otherwise. Neither flag and no other file enters it, so a cache folder (the learned expert
// profile, a converted drafter) never moves; h = the hash of the model's files so far
inline uint64_t dsp_dir_key(uint64_t h, const std::string& dir) {
    struct stat dsb;
    if (stat((dir + "/dspark.bin").c_str(), &dsb) == 0) h = dsp_fnv(h, &dsb.st_size, sizeof dsb.st_size);
    return h;
}
// the drafter's own key, for the names of its derived files (two drafters never share one): the .bin size, the whole
// index (names, dtypes, offsets, shapes) and three DSP_KEY_SPAN samples of the .bin: its head, from the first routed
// expert on (xoff; drafters of one family share every dense tensor before it) and its tail. The file name is not in
// it: the same drafter under another name keeps its files. false: the .bin is unreadable (key untouched)
constexpr size_t DSP_KEY_SPAN = 65536;
inline bool dsp_drafter_key(const std::string& index, const std::string& bp, long long xoff, uint64_t* key) {
    const int fd = open(bp.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat sb;
    bool ok = fstat(fd, &sb) == 0 && S_ISREG(sb.st_mode);
    const int64_t bsize = ok ? (int64_t)sb.st_size : 0;
    uint64_t k = dsp_fnv(1469598103934665603ull, "dspark:", 7);
    k = dsp_fnv(k, &bsize, sizeof bsize);
    k = dsp_fnv(k, index.data(), index.size());
    const int64_t at[3] = {0, (int64_t)xoff, bsize > (int64_t)DSP_KEY_SPAN ? bsize - (int64_t)DSP_KEY_SPAN : 0};
    std::vector<uint8_t> buf(DSP_KEY_SPAN);
    for (int i = 0; i < 3 && ok; i++) {
        if (at[i] < 0 || at[i] > bsize) continue;   // (no routed expert)
        size_t got = 0;
        while (got < DSP_KEY_SPAN) {
            const ssize_t r = pread(fd, buf.data() + got, DSP_KEY_SPAN - got, (off_t)(at[i] + (int64_t)got));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) ok = false;
            if (r <= 0) break;
            got += (size_t)r;
        }
        k = dsp_fnv(k, &at[i], sizeof at[i]);
        k = dsp_fnv(k, buf.data(), got);
    }
    close(fd);
    if (ok) *key = k;
    return ok;
}
// the cb3 file of dspark.* in a cache folder that v2.4.0 filled: that build named it draft_cb3.bin (one per folder,
// made from the dspark.bin whose size is in the folder key). It is taken over under the drafter's keyed name (cb3) by
// a hard link, so nothing is converted again, no second copy is written and a v2.4.0 build still finds its file; a
// file system without hard links gets a rename. Only for stem "dspark" (v2.4.0 read no other drafter), only a file of
// exactly `bytes`, never over an existing keyed file. true = adopted
inline bool dsp_cb3_adopt(const std::string& cache, const std::string& stem, const std::string& cb3, size_t bytes) {
    const std::string old = cache + "/draft_cb3.bin", now = cache + "/" + cb3;
    struct stat sb;
    if (stem != "dspark" || cb3.empty() || lstat(now.c_str(), &sb) == 0) return false;
    if (stat(old.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode) || (size_t)sb.st_size != bytes) return false;
    return link(old.c_str(), now.c_str()) == 0 || rename(old.c_str(), now.c_str()) == 0;
}

// the index file: its text and its entries. "" = fine, else what is wrong with it (what = its file name)
inline std::string dsp_read_index(const std::string& jp, const std::string& what, std::string* text, std::vector<DspEntry>* es) {
    constexpr size_t CAP = (size_t)1 << 26;   // (an index is ~100 KB)
    text->clear();
    es->clear();
    FILE* f = fopen(jp.c_str(), "rb");
    if (!f) return what + ": cannot read it";
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0 && text->size() <= CAP) text->append(buf, n);
    const bool bad = ferror(f) != 0;
    fclose(f);
    if (bad) return what + ": cannot read it";
    if (text->size() > CAP) return what + ": larger than 64 MiB, not a drafter index";
    auto whole = [](const Json& v) { return v.type == Json::Num && v.num >= -9e15 && v.num <= 9e15 && v.num == (double)(long long)v.num; };
    try {
        const Json j = Json::parse(*text);
        const Json& ts = j["tensors"];
        if (ts.type != Json::Arr) return what + ": \"tensors\" is not a list";
        es->resize(ts.arr.size());
        for (size_t i = 0; i < ts.arr.size(); i++) {
            const Json& t = ts.arr[i];
            bool ok = t.type == Json::Arr && t.arr.size() >= 5 && t.arr[0].type == Json::Str && t.arr[1].type == Json::Str &&
                      whole(t.arr[2]) && whole(t.arr[3]) && t.arr[4].type == Json::Arr;
            for (size_t k = 0; ok && k < t.arr[4].arr.size(); k++) ok = whole(t.arr[4].arr[k]);
            if (!ok) {
                es->clear();
                return what + ": entry " + std::to_string(i) + " is not [name, dtype, offset, bytes, [shape]] with whole numbers";
            }
            DspEntry& e = (*es)[i];
            e.name = t.arr[0].str;
            e.dtype = t.arr[1].str;
            e.off = t.arr[2].i();
            e.nb = t.arr[3].i();
            for (const Json& s : t.arr[4].arr) e.shape.push_back(s.i());
        }
    } catch (const std::exception& ex) {
        es->clear();
        return what + ": not a drafter index (" + ex.what() + ")";
    }
    return "";
}

// Everything gguf_model.h decides about the drafter folder at start, in the order it happens:
//  1. the cache folder key (dir_key = dsp_dir_key(h, dir): v2.4.0's, independent of everything below);
//  2. the container (dsp_resolve: --dspark-name's stem, else dspark.*);
//  3. its index against the .bin (dsp_read_index, dsp_check_entry, one type per expert matrix kind, 3 stages x nexp
//     experts when it has routed experts at all);
//  4. the routed experts' path (dsp_iq_plan: cb3 from MXFP4, native i-quants with --dspark-iq 1);
//  5. the drafter's own key and the name of its cb3 file.
// With DSpark on (on != 0) the first problem is err: the start stops with it. With DSpark off nothing here stops the
// start: the problem is one warning in log and the drafter is not registered (use = false, err empty).
// h = the hash of the model's files; d / inter / nexp = the engine's D, INTER and experts per draft stage
struct DspSetup {
    uint64_t dir_key = 0;         // the cache folder key
    bool use = false;             // register the container's tensors (gm_dspark)
    std::string jp, bp, stem;     // the container; empty = none
    size_t bsize = 0;             // bytes of the .bin the index was checked against
    std::vector<DspEntry> es;     // the index
    DspExperts xs;
    DspIqPlan plan;               // plan.native: the experts' formats in plan.code
    uint64_t key = 0;             // dsp_drafter_key
    std::string cb3;              // its cb3 file in the cache folder (an MXFP4 drafter's experts): draft_cb3-<key>.bin
    std::string err;              // stop the start with this
    std::vector<std::string> log; // lines for the log, in order
};
inline DspSetup dsp_setup(uint64_t h, const std::string& dir, const std::string& name, int iq, int on, long long d,
                          long long inter, int nexp) {
    DspSetup s;
    s.dir_key = dsp_dir_key(h, dir);
    auto fail = [&](const std::string why) {   // (a copy: why may be s.plan.err)
        s.use = false;
        s.plan = DspIqPlan();
        if (on) s.err = why;
        else s.log.push_back(dsp_off_warning(why));
        return s;
    };
    std::string jp, bp, why;
    const int r = dsp_resolve(dir, name, &jp, &bp, &why);
    if (r < 0) return fail(why);
    if (r == 0) {
        if (iq && on)
            s.log.push_back("warning: --dspark-iq 1 without --dspark-name: " + dir + " has no dspark.json + dspark.bin, and "
                            "an i-quant drafter is read only when it is named (--dspark-name <stem>, e.g. dspark-xs2)");
        return s;
    }
    s.jp = jp;
    s.bp = bp;
    const std::string jn = jp.substr(jp.rfind('/') + 1);
    s.stem = jn.substr(0, jn.size() - 5);   // minus ".json"
    std::string index;
    if (!(why = dsp_read_index(jp, jn, &index, &s.es)).empty()) return fail(why);
    struct stat sb;
    if (stat(bp.c_str(), &sb) != 0) return fail(bp + ": cannot stat it");
    s.bsize = (size_t)sb.st_size;
    for (const DspEntry& e : s.es)
        if (!(why = dsp_check_entry(e, s.bsize, d, inter, jn)).empty()) return fail(why);
    if (!(why = dsp_expert_types(s.es, &s.xs)).empty()) return fail(jn + ": " + why);
    if (s.xs.n && s.xs.n != 9 * nexp)
        return fail(jn + ": " + std::to_string(s.xs.n) + " routed expert matrices, " + std::to_string(9 * nexp) +
                    " expected (3 stages x " + std::to_string(nexp) + " experts x w1 / w3 / w2)");
    s.plan = dsp_iq_plan(s.xs, iq, on, jn);
    if (!s.plan.err.empty()) return fail(s.plan.err);
    if (!s.plan.note.empty()) s.log.push_back(s.plan.note);
    if (s.plan.skip) return s;
    if (!dsp_drafter_key(index, bp, s.xs.off, &s.key)) return fail(bp + ": cannot read it");
    char nm[48];
    snprintf(nm, sizeof nm, "draft_cb3-%016llx.bin", (unsigned long long)s.key);
    s.cb3 = nm;
    s.use = true;
    return s;
}

}  // namespace dsv4
