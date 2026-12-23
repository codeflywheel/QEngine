// CPU-only unit test of the DSpark drafter container rules (src/dsv4/dspark_fmt.h) [dsv4-dspark-iq]: the size rule of
// every dtype, the entry checks (truncated file, wrong shape, unknown dtype, a shape that overflows), the file-stem
// resolution (--dspark-name wins, else dspark.*; no directory scan), the cache keys (the folder key is v2.4.0's, the
// drafter's own key names its derived file), the expert-format plan, the flag parsers and dsp_setup: the whole
// start-up sequence of gguf_model.h (resolve, index, plan, keys) on drafter folders made here.
// Build: g++ -std=c++20 -O1 -Isrc tests/dspark_fmt_unit.cpp -o /tmp/dfu && /tmp/dfu (from a directory it may write in)
#include "dsv4/dspark_fmt.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace dsv4;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)
static bool has(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

static void put(const std::string& p, const std::string& bytes) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(2); }
    fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
}
// a scratch directory under the test's working directory, removed with everything in it when the test leaves
struct TmpDir {
    std::string p;
    explicit TmpDir(const char* tag) {
        char t[256];
        snprintf(t, sizeof t, "dspark_fmt_unit.%s.XXXXXX", tag);
        if (!mkdtemp(t)) { perror("mkdtemp"); exit(2); }
        p = std::filesystem::absolute(t).string();
    }
    ~TmpDir() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
        if (ec) fprintf(stderr, "warning: cannot remove %s: %s\n", p.c_str(), ec.message().c_str());
    }
    std::string operator/(const std::string& n) const { return p + "/" + n; }
};

static void size_rules() {
    size_t nb = 1;
    // an i-quant expert matrix [2304][5120]: the count the old size rule had no answer for
    EXPECT(dsp_dtype_bytes("IQ2_XXS", 11796480, &nb) && nb == 3041280);
    EXPECT(dsp_dtype_bytes("IQ2_XXS", 256, &nb) && nb == 66);
    EXPECT(dsp_dtype_bytes("IQ2_S", 256, &nb) && nb == 82);
    EXPECT(dsp_dtype_bytes("IQ3_XXS", 256, &nb) && nb == 98);
    EXPECT(dsp_dtype_bytes("IQ3_S", 256, &nb) && nb == 110);
    EXPECT(dsp_dtype_bytes("IQ3_S", 2304 * 5120, &nb) && nb == (size_t)2304 * 20 * 110);
    // the types the container held before (unchanged)
    EXPECT(dsp_dtype_bytes("F32", 7, &nb) && nb == 28);
    EXPECT(dsp_dtype_bytes("BF16", 7, &nb) && nb == 14);
    EXPECT(dsp_dtype_bytes("Q8_0", 64, &nb) && nb == 68);
    EXPECT(dsp_dtype_bytes("MXFP4", 2304 * 5120, &nb) && nb == (size_t)2304 * 5120 / 32 * 17);
    // not whole blocks, unknown dtypes (also i-quants the host decoder does not know)
    EXPECT(!dsp_dtype_bytes("IQ2_XXS", 255, &nb) && nb == 0);
    EXPECT(!dsp_dtype_bytes("Q8_0", 33, &nb));
    EXPECT(!dsp_dtype_bytes("IQ2_XS", 256, &nb));
    EXPECT(!dsp_dtype_bytes("IQ1_S", 256, &nb));
    EXPECT(!dsp_dtype_bytes("Q4_K", 256, &nb));
    EXPECT(!dsp_dtype_bytes("", 1, &nb));
    EXPECT(dsp_iq_code("IQ2_XXS") == 4 && dsp_iq_code("IQ3_XXS") == 5 && dsp_iq_code("IQ2_S") == 6 && dsp_iq_code("IQ3_S") == 7);
    EXPECT(dsp_iq_code("MXFP4") == 0 && dsp_iq_code("IQ2_XS") == 0 && dsp_iq_code("Q8_0") == 0 && dsp_iq_code("IQ1_S") == 0);
}

static DspEntry ent(const std::string& n, const std::string& dt, long long off, long long nb, std::vector<long long> sh) {
    DspEntry e;
    e.name = n;
    e.dtype = dt;
    e.off = off;
    e.nb = nb;
    e.shape = sh;
    return e;
}
static void entry_checks() {
    const long long D = 5120, I = 2304;
    const size_t big = (size_t)1 << 40;
    const std::string w1 = "mtp.0.ffn.experts.0.w1.weight", w2 = "mtp.2.ffn.experts.127.w2.weight";
    EXPECT(dsp_expert_mat(w1) == 0 && dsp_expert_mat("mtp.1.ffn.experts.5.w3.weight") == 1 && dsp_expert_mat(w2) == 2);
    EXPECT(dsp_expert_mat("mtp.0.ffn.shared_experts.w1.weight") == -1 && dsp_expert_mat("mtp.0.ffn.experts.0.w1.scale") == -1);
    // well-formed entries pass: i-quant experts at the start, in the middle and ending exactly at the file's end
    const long long xb = I * (D / 256) * 66;   // one IQ2_XXS expert matrix
    EXPECT(xb == 3041280);
    EXPECT(dsp_check_entry(ent(w1, "IQ2_XXS", 0, xb, {I, D}), (size_t)xb, D, I, "x.json").empty());
    EXPECT(dsp_check_entry(ent(w1, "IQ2_XXS", 4096, xb, {I, D}), (size_t)(4096 + 3 * xb), D, I, "x.json").empty());
    EXPECT(dsp_check_entry(ent(w2, "IQ2_XXS", 4096 + 2 * xb, xb, {D, I}), (size_t)(4096 + 3 * xb), D, I, "x.json").empty());
    EXPECT(dsp_check_entry(ent("mtp.0.attn.attn_sink", "F32", 0, 256, {64}), 256, D, I, "x.json").empty());
    EXPECT(dsp_check_entry(ent(w1, "IQ3_S", 0, I * 20 * 110, {I, D}), big, D, I, "x.json").empty());
    EXPECT(dsp_check_entry(ent(w1, "MXFP4", 0, I * D / 32 * 17, {I, D}), big, D, I, "x.json").empty());
    // truncated: the bytes run past the .bin (by one byte, and by an offset near the type's end)
    std::string e = dsp_check_entry(ent(w1, "IQ2_XXS", 4097, xb, {I, D}), (size_t)(4096 + xb), D, I, "x.json");
    EXPECT(has(e, "past the end") && has(e, w1) && has(e, "x.json"));
    EXPECT(has(dsp_check_entry(ent(w1, "IQ2_XXS", 1ll << 62, xb, {I, D}), big, D, I, "x.json"), "past the end"));
    // wrong shape: transposed, 1-d, other size, and a row that is not whole blocks
    EXPECT(has(dsp_check_entry(ent(w1, "IQ2_XXS", 0, xb, {D, I}), big, D, I, "x.json"), "[2304, 5120] expected"));
    EXPECT(has(dsp_check_entry(ent(w2, "IQ2_XXS", 0, xb, {I, D}), big, D, I, "x.json"), "[5120, 2304] expected"));
    EXPECT(has(dsp_check_entry(ent(w1, "IQ2_XXS", 0, xb, {I * D}), big, D, I, "x.json"), "not 2-d"));
    EXPECT(has(dsp_check_entry(ent("mtp.0.x", "IQ2_XXS", 0, 66, {2, 128}), big, D, I, "x.json"), "not whole 256-value blocks"));
    EXPECT(has(dsp_check_entry(ent("mtp.0.x", "F32", 0, 4, {-1}), big, D, I, "x.json"), "negative"));
    EXPECT(dsp_check_entry(ent("mtp.0.scalar", "F32", 8, 4, {}), 12, D, I, "x.json").empty());   // a scalar, as before
    EXPECT(has(dsp_check_entry(ent("mtp.0.scalar", "F32", 9, 4, {}), 12, D, I, "x.json"), "past the end"));
    // bytes against the size rule (the old abort, now with the expected count)
    e = dsp_check_entry(ent(w1, "IQ2_XXS", 0, xb + 1, {I, D}), big, D, I, "x.json");
    EXPECT(has(e, "3041281 bytes for 11796480 values (3041280 expected)"));
    // unknown dtype: named, with the list of known ones; an i-quant the engine has no kernel for says so
    e = dsp_check_entry(ent(w1, "Q4_K", 0, xb, {I, D}), big, D, I, "x.json");
    EXPECT(has(e, "unknown dtype") && has(e, "Q4_K") && has(e, "IQ3_S"));
    for (const char* t : {"IQ1_S", "IQ1_M", "IQ2_XS", "IQ3_XS", "IQ4_XS"}) {
        e = dsp_check_entry(ent(w1, t, 0, xb, {I, D}), big, D, I, "x.json");
        EXPECT(has(e, "not supported") && has(e, t) && has(e, "IQ2_XXS, IQ2_S, IQ3_XXS"));
    }
    // a shape whose value count does not fit 64 bits: refused, never wrapped around to a small "valid" count
    // (2^32 x 2^32 = 2^64 -> 0 values = 0 bytes, which the size rule would accept)
    e = dsp_check_entry(ent("mtp.0.x", "F32", 0, 0, {1ll << 32, 1ll << 32}), big, D, I, "x.json");
    EXPECT(has(e, "too many values"));
    e = dsp_check_entry(ent("mtp.0.x", "F32", 0, 4, {1ll << 62, 4, 1ll << 62, 4}), big, D, I, "x.json");
    EXPECT(has(e, "too many values"));
    e = dsp_check_entry(ent("mtp.0.x", "F32", 0, 0, {1ll << 62, 4}), big, D, I, "x.json");   // (x 4 bytes overflows)
    EXPECT(has(e, "too many values"));
    EXPECT(dsp_check_entry(ent("mtp.0.x", "F32", 0, 0, {1ll << 40, 0}), big, D, I, "x.json").empty());   // an empty tensor
}

static std::vector<DspEntry> experts(const char* t1, const char* t3, const char* t2) {
    std::vector<DspEntry> v;
    v.push_back(ent("mtp.0.attn.attn_sink", "F32", 0, 256, {64}));
    for (int s = 0; s < 3; s++)
        for (int x = 0; x < 2; x++) {
            const std::string p = "mtp." + std::to_string(s) + ".ffn.experts." + std::to_string(x) + ".";
            v.push_back(ent(p + "w1.weight", t1, 0, 0, {}));
            v.push_back(ent(p + "w3.weight", t3, 0, 0, {}));
            v.push_back(ent(p + "w2.weight", t2, 0, 0, {}));
        }
    return v;
}
static void expert_plan() {
    DspExperts x;
    EXPECT(dsp_expert_types(experts("IQ2_XXS", "IQ2_XXS", "IQ2_XXS"), &x).empty() && x.n == 18 && x.dt[2] == "IQ2_XXS");
    // an i-quant drafter without the flag and DSpark on -> a clear stop naming the flag (never an automatic switch)
    DspIqPlan p = dsp_iq_plan(x, 0, 1, "dspark-xs2.json");
    EXPECT(!p.native && !p.skip && has(p.err, "--dspark-iq 1") && has(p.err, "IQ2_XXS") && has(p.err, "dspark-xs2.json"));
    // with the flag: native, format codes per matrix
    p = dsp_iq_plan(x, 1, 1, "d");
    EXPECT(p.native && p.err.empty() && p.code[0] == 4 && p.code[1] == 4 && p.code[2] == 4);
    // DSpark off: nothing aborts, nothing is registered (with or without the flag)
    p = dsp_iq_plan(x, 0, 0, "d");
    EXPECT(!p.native && p.skip && p.err.empty() && p.code[0] == 0);
    p = dsp_iq_plan(x, 1, 0, "d");
    EXPECT(!p.native && p.skip && p.err.empty());
    // MXFP4 drafter: unchanged path whatever the flag; with the flag a note that says how an i-quant one is named
    EXPECT(dsp_expert_types(experts("MXFP4", "MXFP4", "MXFP4"), &x).empty());
    p = dsp_iq_plan(x, 0, 1, "d");
    EXPECT(!p.native && !p.skip && p.err.empty() && p.note.empty());
    p = dsp_iq_plan(x, 1, 1, "d");
    EXPECT(!p.native && !p.skip && p.err.empty() && has(p.note, "MXFP4") && has(p.note, "--dspark-name"));
    p = dsp_iq_plan(x, 0, 0, "d");
    EXPECT(!p.native && !p.skip && p.err.empty());
    // other i-quants, and a down matrix of another i-quant type (as the main model's GGUF experts have)
    EXPECT(dsp_expert_types(experts("IQ3_XXS", "IQ3_XXS", "IQ3_S"), &x).empty());
    p = dsp_iq_plan(x, 1, 1, "d");
    EXPECT(p.native && p.code[0] == 5 && p.code[1] == 5 && p.code[2] == 7);
    EXPECT(dsp_expert_types(experts("IQ2_S", "IQ2_S", "IQ2_S"), &x).empty());
    EXPECT(dsp_iq_plan(x, 1, 1, "d").code[2] == 6);
    // gate and up of different types: refused (one kernel type for both)
    EXPECT(dsp_expert_types(experts("IQ2_XXS", "IQ2_S", "IQ2_XXS"), &x).empty());
    p = dsp_iq_plan(x, 1, 1, "d");
    EXPECT(!p.native && has(p.err, "differ"));
    // i-quant mixed with MXFP4: refused
    EXPECT(dsp_expert_types(experts("IQ2_XXS", "IQ2_XXS", "MXFP4"), &x).empty());
    p = dsp_iq_plan(x, 1, 1, "d");
    EXPECT(!p.native && has(p.err, "all MXFP4 or all i-quants"));
    // two types for one matrix kind across experts: refused by the collector
    std::vector<DspEntry> v = experts("IQ2_XXS", "IQ2_XXS", "IQ2_XXS");
    v.back().dtype = "IQ3_S";
    EXPECT(has(dsp_expert_types(v, &x), "one type per matrix kind"));
}

static void flags() {
    int iq = 7;
    EXPECT(dsp_parse_iq("1", &iq).empty() && iq == 1);
    EXPECT(dsp_parse_iq("0", &iq).empty() && iq == 0);
    iq = 0;
    EXPECT(has(dsp_parse_iq("2", &iq), "0 or 1") && iq == 0);
    EXPECT(!dsp_parse_iq("yes", &iq).empty() && !dsp_parse_iq("", &iq).empty());
    EXPECT(dsp_stem_check("dspark-xs2").empty() && dsp_stem_check("dspark").empty());
    EXPECT(!dsp_stem_check("").empty() && !dsp_stem_check("a/b").empty() && !dsp_stem_check("..").empty());
    EXPECT(has(dsp_stem_check("dspark-xs2.json"), "without .json") && has(dsp_stem_check("x.bin"), "without .bin"));
}

static void resolution() {
    const TmpDir d("res");
    std::string jp, bp, err;
    // nothing there: none (DSpark off as before); a named stem must exist
    EXPECT(dsp_resolve(d.p, "", &jp, &bp, &err) == 0 && err.empty());
    EXPECT(dsp_resolve(d.p, "dspark-xs2", &jp, &bp, &err) == -1 && has(err, "dspark-xs2.json") && has(err, "dspark-xs2.bin"));
    // only tagged files: never picked without --dspark-name (no directory scan)
    put(d / "dspark-xs2.json", "{}");
    put(d / "dspark-xs2.bin", "x");
    put(d / "dspark-xs1.json", "{}");
    put(d / "dspark-xs1.bin", "x");
    EXPECT(dsp_resolve(d.p, "", &jp, &bp, &err) == 0);
    EXPECT(dsp_resolve(d.p, "dspark-xs2", &jp, &bp, &err) == 1 && jp == d / "dspark-xs2.json" && bp == d / "dspark-xs2.bin" &&
           err.empty());
    EXPECT(dsp_resolve(d.p, "dspark-xs1", &jp, &bp, &err) == 1 && bp == d / "dspark-xs1.bin");
    // a named stem with one file missing: an error naming the missing one
    put(d / "dspark-xs3.json", "{}");
    EXPECT(dsp_resolve(d.p, "dspark-xs3", &jp, &bp, &err) == -1 && has(err, "dspark-xs3.bin") && !has(err, "xs3.json"));
    // an invalid stem
    EXPECT(dsp_resolve(d.p, "../dspark-xs2", &jp, &bp, &err) == -1 && has(err, "no path"));
    // dspark.json alone is not a container (as before)
    put(d / "dspark.json", "{}");
    EXPECT(dsp_resolve(d.p, "", &jp, &bp, &err) == 0);
    // dspark.* present: used when no name is given ...
    put(d / "dspark.bin", "y");
    EXPECT(dsp_resolve(d.p, "", &jp, &bp, &err) == 1 && jp == d / "dspark.json" && bp == d / "dspark.bin" && err.empty());
    EXPECT(dsp_resolve(d.p, "dspark", &jp, &bp, &err) == 1 && bp == d / "dspark.bin");
    // ... and an explicit name wins over it: the named drafter is the one read
    EXPECT(dsp_resolve(d.p, "dspark-xs2", &jp, &bp, &err) == 1 && jp == d / "dspark-xs2.json" && bp == d / "dspark-xs2.bin");
    // a named stem that is missing is an error even beside a complete dspark.* (never a silent fallback)
    EXPECT(dsp_resolve(d.p, "dspark-xs9", &jp, &bp, &err) == -1 && has(err, "dspark-xs9"));
    EXPECT(dsp_resolve(d.p, "dspark-xs3", &jp, &bp, &err) == -1 && has(err, "dspark-xs3.bin"));
    // directories named like the files are not files
    const TmpDir d2("dirs");
    mkdir((d2 / "dspark.json").c_str(), 0755);
    mkdir((d2 / "dspark.bin").c_str(), 0755);
    EXPECT(dsp_resolve(d2.p, "", &jp, &bp, &err) == 0);
}

// ---- drafter folders for the key and dsp_setup rows: small dimensions (d 512, inter 256, 2 experts per stage)
constexpr long long TD = 512, TI = 256;
constexpr int TNE = 2;
static size_t bytes_of(const std::string& dt, long long ne) {
    size_t nb = 0;
    if (!dsp_dtype_bytes(dt, (size_t)ne, &nb)) { fprintf(stderr, "bytes_of %s %lld\n", dt.c_str(), ne); exit(2); }
    return nb;
}
// writes <dir>/<stem>.json + .bin: one F32 tensor, then 3 x TNE experts of dtype (w1, w3: xt; w2: xt2); seed varies the bytes
struct Made { std::string index; std::string bin; long long xoff = -1; };
static Made make_drafter(const std::string& dir, const std::string& stem, const std::string& xt, const std::string& xt2,
                         unsigned seed = 1, int stages = 3) {
    Made m;
    std::string js = "{\"tensors\": [";
    auto add = [&](const std::string& name, const std::string& dt, std::vector<long long> sh) {
        long long ne = 1;
        for (long long s : sh) ne *= s;
        const size_t nb = bytes_of(dt, ne);
        if (js.back() != '[') js += ", ";
        js += "[\"" + name + "\", \"" + dt + "\", " + std::to_string(m.bin.size()) + ", " + std::to_string(nb) + ", [";
        for (size_t i = 0; i < sh.size(); i++) js += (i ? ", " : "") + std::to_string(sh[i]);
        js += "]]";
        if (m.xoff < 0 && dsp_expert_mat(name) >= 0) m.xoff = (long long)m.bin.size();
        for (size_t i = 0; i < nb; i++) m.bin.push_back((char)((m.bin.size() * 2654435761u + seed * 97u) >> 13));
    };
    add("mtp.0.attn.attn_sink", "F32", {70000});   // (280000 bytes: the first expert starts past the head span)
    for (int s = 0; s < stages; s++)
        for (int x = 0; x < TNE; x++) {
            const std::string p = "mtp." + std::to_string(s) + ".ffn.experts." + std::to_string(x) + ".";
            add(p + "w1.weight", xt, {TI, TD});
            add(p + "w3.weight", xt, {TI, TD});
            add(p + "w2.weight", xt2, {TD, TI});
        }
    add("mtp.2.norm.weight", "F32", {70000});
    js += "]}";
    m.index = js;
    put(dir + "/" + stem + ".json", js);
    put(dir + "/" + stem + ".bin", m.bin);
    return m;
}
static void flip(const std::string& path, size_t at) {
    const int fd = open(path.c_str(), O_RDWR);
    char c = 0;
    if (fd < 0 || pread(fd, &c, 1, (off_t)at) != 1) { perror("flip"); exit(2); }
    c ^= 1;
    if (pwrite(fd, &c, 1, (off_t)at) != 1) { perror("flip"); exit(2); }
    close(fd);
}
static DspSetup setup(const std::string& dir, const std::string& name, int iq, int on) {
    return dsp_setup(1469598103934665603ull, dir, name, iq, on, TD, TI, TNE);
}
static int warnings(const DspSetup& s) {
    int n = 0;
    for (const std::string& l : s.log) n += has(l, "warning");
    return n;
}

// the cache folder key: exactly v2.4.0's (the hash of the model files, then the size of <dir>/dspark.bin when that
// file exists), whatever --dspark-name / --dspark-iq say and whatever else the drafter folder holds
static uint64_t v240_folder_key(uint64_t h, const std::string& dspark_dir) {   // gguf_model.h gm_prepare at b6e103c
    struct stat dsb;
    if (stat((dspark_dir + "/dspark.bin").c_str(), &dsb) == 0)
        for (size_t i = 0; i < sizeof dsb.st_size; i++) h = (h ^ ((const uint8_t*)&dsb.st_size)[i]) * 1099511628211ull;
    return h;
}
static void folder_key() {
    const uint64_t h0 = 1469598103934665603ull, h1 = 0x1234567890abcdefull;
    const TmpDir d("fk");
    // no drafter at all: the model's hash unchanged
    EXPECT(v240_folder_key(h0, d.p) == h0);
    EXPECT(setup(d.p, "", 0, 1).dir_key == h0 && setup(d.p, "", 1, 0).dir_key == h0);
    // only a tagged drafter: still unchanged, named or not, flag or not (toggling --dspark-name keeps the folder)
    make_drafter(d.p, "dspark-xs2", "IQ2_XXS", "IQ2_XXS");
    for (const char* name : {"", "dspark-xs2", "dspark-none"})
        for (int iq = 0; iq < 2; iq++)
            for (int on = 0; on < 2; on++) EXPECT(setup(d.p, name, iq, on).dir_key == h0);
    // dspark.* there: its .bin size enters, as in v2.4.0, and nothing else of it
    const Made m = make_drafter(d.p, "dspark", "MXFP4", "MXFP4");
    const uint64_t want = v240_folder_key(h0, d.p);
    EXPECT(want != h0);
    for (const char* name : {"", "dspark", "dspark-xs2", "dspark-none"})
        for (int iq = 0; iq < 2; iq++)
            for (int on = 0; on < 2; on++) EXPECT(setup(d.p, name, iq, on).dir_key == want);
    EXPECT(dsp_setup(h1, d.p, "", 0, 1, TD, TI, TNE).dir_key == v240_folder_key(h1, d.p));
    // same size, other bytes and another index: the folder stays (the drafter's own key moves, below)
    flip(d / "dspark.bin", 100);
    EXPECT(setup(d.p, "", 0, 1).dir_key == want);
    // another size: another folder (as v2.4.0)
    put(d / "dspark.bin", m.bin + "z");
    EXPECT(setup(d.p, "", 0, 0).dir_key != want && setup(d.p, "", 0, 0).dir_key == v240_folder_key(h0, d.p));
    // dspark.bin without dspark.json: no container, but its size is in the key (v2.4.0 stat'ed the .bin alone)
    std::filesystem::remove(d / "dspark.json");
    const DspSetup s = setup(d.p, "", 0, 1);
    EXPECT(!s.use && s.dir_key == v240_folder_key(h0, d.p) && s.dir_key != h0);
}

static uint64_t key_of(const std::string& dir, const std::string& stem, const Made& m, bool* ok) {
    uint64_t k = 0;
    *ok = dsp_drafter_key(m.index, dir + "/" + stem + ".bin", m.xoff, &k);
    return k;
}
static void drafter_key() {
    const TmpDir a("ka"), b("kb");
    const Made m = make_drafter(a.p, "dspark", "IQ2_XXS", "IQ2_XXS");
    make_drafter(b.p, "dspark", "IQ2_XXS", "IQ2_XXS");
    EXPECT(m.xoff == 280000 && m.bin.size() > 3 * DSP_KEY_SPAN + (size_t)m.xoff + 200000);
    bool ok1 = false, ok2 = false;
    const uint64_t ka = key_of(a.p, "dspark", m, &ok1);
    // the same drafter in another dir, and under another file name: the same key (the key is the content)
    EXPECT(ok1 && ka == key_of(b.p, "dspark", m, &ok2) && ok2);
    make_drafter(b.p, "dspark-xs2", "IQ2_XXS", "IQ2_XXS");
    EXPECT(ka == key_of(b.p, "dspark-xs2", m, &ok2) && ok2);
    // same size, one other byte in the head, in the first routed expert, in the tail: three other keys (the old
    // key was the size alone; two drafters that share their dense tensors differ from the first expert on)
    const size_t at[3] = {100, (size_t)m.xoff + 5, m.bin.size() - 7};
    for (size_t p : at) {
        flip(b / "dspark.bin", p);
        EXPECT(ka != key_of(b.p, "dspark", m, &ok2) && ok2);
        flip(b / "dspark.bin", p);
        EXPECT(ka == key_of(b.p, "dspark", m, &ok2));
    }
    // the three spans are bounded: a byte outside them does not move the key
    flip(b / "dspark.bin", DSP_KEY_SPAN + 10);
    EXPECT(ka == key_of(b.p, "dspark", m, &ok2));
    flip(b / "dspark.bin", (size_t)m.xoff + DSP_KEY_SPAN + 10);
    EXPECT(ka == key_of(b.p, "dspark", m, &ok2));
    // other size
    put(b / "dspark.bin", m.bin + "z");
    EXPECT(ka != key_of(b.p, "dspark", m, &ok2) && ok2);
    // other index (a dtype), same bin
    put(b / "dspark.bin", m.bin);
    Made m2 = m;
    m2.index[m2.index.find("F32")] = 'G';
    EXPECT(ka != key_of(b.p, "dspark", m2, &ok2) && ok2);
    // a file shorter than a span, and no routed expert (xoff -1): still a key
    put(b / "tiny.bin", "abc");
    Made t;
    t.index = "{}";
    uint64_t kt = 0;
    EXPECT(dsp_drafter_key(t.index, b / "tiny.bin", -1, &kt) && kt != 0);
    // unreadable: false, the key untouched
    uint64_t k = 42;
    EXPECT(!dsp_drafter_key(m.index, b / "none.bin", 0, &k) && k == 42);
}

// dsp_setup: what gguf_model.h does with a drafter folder at start
static void start_sequence() {
    const TmpDir d("seq");
    // 1. no drafter: nothing to register, nothing said; --dspark-iq 1 alone says how an i-quant drafter is named
    DspSetup s = setup(d.p, "", 0, 1);
    EXPECT(!s.use && s.err.empty() && s.log.empty() && s.stem.empty() && s.cb3.empty());
    s = setup(d.p, "", 1, 1);
    EXPECT(!s.use && s.err.empty() && s.log.size() == 1 && has(s.log[0], "--dspark-iq 1") && has(s.log[0], "--dspark-name"));
    // 2. only a tagged i-quant drafter: never read unless named (with and without --dspark-iq 1)
    const Made xs2 = make_drafter(d.p, "dspark-xs2", "IQ2_XXS", "IQ2_XXS");
    s = setup(d.p, "", 0, 1);
    EXPECT(!s.use && s.err.empty() && s.log.empty());
    s = setup(d.p, "", 1, 1);
    EXPECT(!s.use && s.err.empty() && s.log.size() == 1 && has(s.log[0], "--dspark-name"));
    // 3. named, with the flag: native i-quant experts, the format codes, no cb3 file
    s = setup(d.p, "dspark-xs2", 1, 1);
    EXPECT(s.use && s.err.empty() && s.plan.native && s.plan.code[0] == 4 && s.plan.code[1] == 4 && s.plan.code[2] == 4);
    EXPECT(s.stem == "dspark-xs2" && s.jp == d / "dspark-xs2.json" && s.bp == d / "dspark-xs2.bin");
    EXPECT(s.bsize == xs2.bin.size() && s.es.size() == (size_t)2 + 9 * TNE && s.xs.n == 9 * TNE && warnings(s) == 0);
    bool ok = false;
    const uint64_t kx = key_of(d.p, "dspark-xs2", xs2, &ok);
    EXPECT(ok && s.key == kx && kx != 0);
    // 4. named, IQ without the flag, DSpark on: the start stops with the flag's name (never switched on by itself)
    s = setup(d.p, "dspark-xs2", 0, 1);
    EXPECT(!s.use && !s.plan.native && has(s.err, "--dspark-iq 1") && has(s.err, "IQ2_XXS") && has(s.err, "dspark-xs2.json"));
    // 5. named, --no-dspark: not registered, no error, one line (with or without the flag)
    for (int iq = 0; iq < 2; iq++) {
        s = setup(d.p, "dspark-xs2", iq, 0);
        EXPECT(!s.use && !s.plan.native && s.err.empty() && s.log.size() == 1 && has(s.log[0], "not registered"));
    }
    // 6. both present: dspark.* (MXFP4) when no name is given; the named one when it is; a missing name is an error
    const Made std_ = make_drafter(d.p, "dspark", "MXFP4", "MXFP4", 2);
    s = setup(d.p, "", 0, 1);
    EXPECT(s.use && s.err.empty() && !s.plan.native && s.stem == "dspark" && s.bp == d / "dspark.bin" && s.log.empty());
    const uint64_t kd = key_of(d.p, "dspark", std_, &ok);
    char nm[64];
    snprintf(nm, sizeof nm, "draft_cb3-%016llx.bin", (unsigned long long)kd);
    EXPECT(ok && s.key == kd && kd != kx && s.cb3 == nm);
    s = setup(d.p, "", 1, 1);   // --dspark-iq 1 alone beside an MXFP4 dspark.*: the cb3 path, and a line naming --dspark-name
    EXPECT(s.use && !s.plan.native && s.stem == "dspark" && s.log.size() == 1 && has(s.log[0], "MXFP4") &&
           has(s.log[0], "--dspark-name"));
    s = setup(d.p, "dspark-xs2", 1, 1);
    EXPECT(s.use && s.plan.native && s.stem == "dspark-xs2" && s.bp == d / "dspark-xs2.bin" && s.key == kx && s.log.empty());
    s = setup(d.p, "dspark", 0, 1);
    EXPECT(s.use && !s.plan.native && s.stem == "dspark" && s.key == kd);
    s = setup(d.p, "dspark-xs9", 1, 1);
    EXPECT(!s.use && has(s.err, "dspark-xs9") && has(s.err, "not found"));
    s = setup(d.p, "dspark-xs9", 1, 0);   // (--no-dspark: a warning, no stop, and no fallback to dspark.*)
    EXPECT(!s.use && s.err.empty() && s.stem.empty() && warnings(s) == 1 && s.log.size() == 1 && has(s.log[0], "not registered"));
    // 7. an MXFP4 dspark.* with --no-dspark: registered as in v2.4.0 (its tensors are simply not used), nothing said
    s = setup(d.p, "", 0, 0);
    EXPECT(s.use && s.err.empty() && s.log.empty() && !s.plan.native && !s.plan.skip);
    // 8. two MXFP4 drafters of one size: two cb3 files in the one folder
    const TmpDir e("seq2");
    make_drafter(e.p, "dspark", "MXFP4", "MXFP4", 3);
    const DspSetup s2 = setup(e.p, "", 0, 1);
    s = setup(d.p, "", 0, 1);
    EXPECT(s2.use && s2.bsize == s.bsize && s2.dir_key == s.dir_key && s2.key != s.key && s2.cb3 != s.cb3);
    // 9. other i-quants: w2 of another type than w1 / w3
    make_drafter(e.p, "dspark-mix", "IQ3_XXS", "IQ3_S");
    s = setup(e.p, "dspark-mix", 1, 1);
    EXPECT(s.use && s.plan.native && s.plan.code[0] == 5 && s.plan.code[1] == 5 && s.plan.code[2] == 7);
}

// a drafter that cannot be used: with DSpark on the start stops with the reason; with --no-dspark the start goes on with
// exactly one warning and the drafter is not registered
static void broken_drafters() {
    struct Row { const char* what; const char* expect; };
    auto both = [&](const std::string& dir, const std::string& name, const char* what, const char* expect) {
        for (int iq = 0; iq < 2; iq++) {
            DspSetup s = setup(dir, name, iq, 1);
            if (!(!s.use && has(s.err, expect))) {
                fprintf(stderr, "FAIL broken drafter (%s), DSpark on, iq %d: use %d, err '%s', '%s' expected\n", what, iq,
                        (int)s.use, s.err.c_str(), expect);
                fails++;
            }
            s = setup(dir, name, iq, 0);
            if (!(!s.use && s.err.empty() && s.log.size() == 1 && warnings(s) == 1 && has(s.log[0], expect) &&
                  has(s.log[0], "not registered"))) {
                fprintf(stderr, "FAIL broken drafter (%s), --no-dspark, iq %d: use %d, err '%s', %zu log lines%s%s\n", what, iq,
                        (int)s.use, s.err.c_str(), s.log.size(), s.log.empty() ? "" : ": ", s.log.empty() ? "" : s.log[0].c_str());
                fails++;
            }
        }
    };
    {   // a truncated .bin (a partial download)
        const TmpDir d("trunc");
        const Made m = make_drafter(d.p, "dspark-xs2", "IQ2_XXS", "IQ2_XXS");
        put(d / "dspark-xs2.bin", m.bin.substr(0, m.bin.size() - 300000));
        both(d.p, "dspark-xs2", "truncated .bin", "past the end");
        const Made n = make_drafter(d.p, "dspark", "MXFP4", "MXFP4");
        put(d / "dspark.bin", n.bin.substr(0, n.bin.size() / 2));
        both(d.p, "", "truncated dspark.bin", "past the end");
    }
    {   // an index that is not JSON, not an index, or has a malformed entry
        const TmpDir d("json");
        put(d / "dspark.bin", "x");
        put(d / "dspark.json", "{\"tensors\": [[\"a\", \"F32\", 0, 4");
        both(d.p, "", "cut-off JSON", "dspark.json");
        put(d / "dspark.json", "[1, 2]");
        both(d.p, "", "no tensors key", "dspark.json");
        put(d / "dspark.json", "{\"tensors\": 3}");
        both(d.p, "", "tensors not a list", "not a list");
        put(d / "dspark.json", "{\"tensors\": [[\"a\", \"F32\", 0]]}");
        both(d.p, "", "short entry", "entry 0");
        put(d / "dspark.json", "{\"tensors\": [[\"a\", \"F32\", \"0\", 4, [1]]]}");
        both(d.p, "", "offset as a string", "entry 0");
        put(d / "dspark.json", "{\"tensors\": [[\"a\", \"F32\", 0, 4, [1e30]]]}");
        both(d.p, "", "a dimension out of range", "entry 0");
        put(d / "dspark.json", "");
        both(d.p, "", "empty index", "dspark.json");
    }
    {   // an unknown dtype, an i-quant without a kernel, a wrong shape, mixed types, missing experts
        const TmpDir d("ent");
        Made m = make_drafter(d.p, "dspark-xs", "IQ2_XXS", "IQ2_XXS");
        std::string js = m.index;
        for (size_t p; (p = js.find("IQ2_XXS")) != std::string::npos;) js.replace(p, 7, "IQ1_S");
        put(d / "dspark-xs.json", js);
        both(d.p, "dspark-xs", "IQ1_S experts", "IQ1_S is not supported");
        js = m.index;
        js.replace(js.find("F32"), 3, "F64");
        put(d / "dspark-xs.json", js);
        both(d.p, "dspark-xs", "unknown dtype", "unknown dtype");
        js = m.index;
        const std::string sh = "[" + std::to_string(TI) + ", " + std::to_string(TD) + "]";
        js.replace(js.find(sh), sh.size(), "[" + std::to_string(TD) + ", " + std::to_string(TI) + "]");
        put(d / "dspark-xs.json", js);
        both(d.p, "dspark-xs", "transposed expert", "expected");
        js = m.index;
        js.replace(js.rfind("IQ2_XXS"), 7, "IQ2_S");
        put(d / "dspark-xs.json", js);
        both(d.p, "dspark-xs", "an expert of another type", "IQ2_S");
        make_drafter(d.p, "dspark-two", "IQ2_XXS", "IQ2_XXS", 1, 2);   // 2 of 3 stages
        both(d.p, "dspark-two", "a stage missing", "routed expert matrices");
        make_drafter(d.p, "dspark-gu", "IQ2_XXS", "IQ2_XXS");
        m = make_drafter(d.p, "dspark-mx", "MXFP4", "IQ2_XXS");
        both(d.p, "dspark-mx", "MXFP4 mixed with an i-quant", "all MXFP4 or all i-quants");
    }
    {   // the .bin unreadable (a directory in its place is not a file: the named stem is incomplete)
        const TmpDir d("nobin");
        put(d / "dspark-xs2.json", "{\"tensors\": []}");
        mkdir((d / "dspark-xs2.bin").c_str(), 0755);
        both(d.p, "dspark-xs2", "the .bin is a directory", "not found");
    }
}

// the cb3 file of dspark.* in a cache folder that v2.4.0 filled (draft_cb3.bin): taken over under the keyed name,
// never converted again, never left behind as a second copy
static void cb3_adoption() {
    const TmpDir c("cb3");
    const std::string legacy = c / "draft_cb3.bin", keyed = "draft_cb3-0123456789abcdef.bin";
    const std::string data(5000, 'q');
    auto ino = [](const std::string& p) {
        struct stat sb;
        return stat(p.c_str(), &sb) == 0 ? (long long)sb.st_ino : -1ll;
    };
    // nothing to adopt
    EXPECT(!dsp_cb3_adopt(c.p, "dspark", keyed, data.size()) && ino(c / keyed) < 0);
    // a legacy file of another size (an unfinished or foreign one): left alone
    put(legacy, data + "x");
    EXPECT(!dsp_cb3_adopt(c.p, "dspark", keyed, data.size()) && ino(c / keyed) < 0 && ino(legacy) > 0);
    // a named drafter never takes the file v2.4.0 made from dspark.*
    put(legacy, data);
    EXPECT(!dsp_cb3_adopt(c.p, "dspark-xs2", keyed, data.size()) && ino(c / keyed) < 0);
    // dspark.*: adopted, one inode under both names (a v2.4.0 build still finds its file; no second 5.3 GB)
    EXPECT(dsp_cb3_adopt(c.p, "dspark", keyed, data.size()));
    EXPECT(ino(c / keyed) > 0 && ino(c / keyed) == ino(legacy));
    // the keyed file already there: nothing touched
    put(c / keyed, std::string(5000, 'r'));
    const long long before = ino(c / keyed);
    EXPECT(!dsp_cb3_adopt(c.p, "dspark", keyed, data.size()) && ino(c / keyed) == before);
}

int main() {
    size_rules();
    entry_checks();
    expert_plan();
    flags();
    resolution();
    folder_key();
    drafter_key();
    start_sequence();
    broken_drafters();
    cb3_adoption();
    if (fails) { fprintf(stderr, "dspark_fmt_unit: %d failure(s)\n", fails); return 1; }
    printf("dspark_fmt_unit: ok\n");
    return 0;
}
