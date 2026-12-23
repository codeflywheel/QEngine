// [dsv4-vision] The CPU reference of the DeepSeek-V4 vision tower as a command (src/dsv4/dsv4_vision_ref.h): no GPU.
//
//   g++ -std=c++20 -O3 -march=native -pthread -Isrc tools/dsv4_vision_ref.cpp -o dsv4_vision_ref
//
//   dsv4_vision_ref encode --vision DIR --rgb FILE --size WxH --out OUT.bf16 [--mode exact|engine|bf16]
//                          [--round PLACE=exact|bf16|fp16 ...] [--attn plain|bf16|fused] [--float-sums] [--threads N]
//       The rows of the picture's span, in the layout of the engine's DSV4_VISDUMP image_<k>.bf16. FILE: width *
//       height * 3 bytes of RGB, already at the size the server would send (both sides multiples of the patch size).
//       --mode exact (default): nothing rounded; engine: the rounding of the GPU tower; bf16: a BF16 model step by
//       step. PLACE: norm, qkv, attn_out, mlp, aligner (overrides the mode at one place, to trace a deviation).
//       A 1,024-token picture takes a few minutes on a many-core machine.
//   dsv4_vision_ref compare A.bf16 B.bf16 (--vision DIR | --dim N)
//       Per-row cosine of two dumps: mean, minimum and its row, rows below 0.999 and 0.99.
//   dsv4_vision_ref gate --exact E.bf16 --mine M.bf16 --other O.bf16 (--vision DIR | --dim N) [--min-mean 0.999] [--slack 0.005]
//       The tower check of a GPU build for one picture: M against the reference E must reach the mean, and its worst
//       row must not be more than the slack below the worst row of another engine's dump O against E.
//       Prints TOWER GATE PASS or TOWER GATE FAIL; exit status 0 or 1 (2: a file or an argument is wrong).
#include "dsv4/dsv4_vision_ref.h"

#include <cstdio>
#include <cstdlib>
#include <map>

using namespace dsv4vis;

static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t buf[1 << 16];
    size_t n;
    out.clear();
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + n);
    fclose(f);
    return true;
}
static bool read_rows(const std::string& path, std::vector<uint16_t>& out) {
    std::vector<uint8_t> b;
    if (!read_file(path, b) || b.empty() || b.size() % 2 != 0) {
        fprintf(stderr, "dsv4_vision_ref: %s: not a BF16 row file\n", path.c_str());
        return false;
    }
    out.resize(b.size() / 2);
    memcpy(out.data(), b.data(), b.size());
    return true;
}
static int usage() {
    fprintf(stderr, "usage: dsv4_vision_ref encode --vision DIR --rgb FILE --size WxH --out OUT.bf16 [--mode exact|engine|bf16]\n"
                    "           [--round PLACE=exact|bf16|fp16 ...] [--attn plain|bf16|fused] [--float-sums] [--threads N]\n"
                    "       dsv4_vision_ref compare A.bf16 B.bf16 (--vision DIR | --dim N)\n"
                    "       dsv4_vision_ref gate --exact E.bf16 --mine M.bf16 --other O.bf16 (--vision DIR | --dim N)\n"
                    "           [--min-mean 0.999] [--slack 0.005]\n");
    return 2;
}
static bool round_of(const std::string& s, RefOpt::Round& r) {
    if (s == "exact") r = RefOpt::EXACT;
    else if (s == "bf16") r = RefOpt::BF16;
    else if (s == "fp16") r = RefOpt::FP16;
    else return false;
    return true;
}
static void print_stats(const char* what, const RowStats& s) {
    printf("%s: rows %d, mean %.6f, min %.6f (row %d), rows below 0.999: %d, below 0.99: %d\n", what, s.rows, s.mean, s.min, s.min_row,
           s.below_999, s.below_99);
}

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string cmd = argv[1];
    std::map<std::string, std::string> a;
    std::vector<std::string> pos, rounds;
    for (int i = 2; i < argc; i++) {
        const std::string k = argv[i];
        if (k == "--float-sums") a[k] = "1";
        else if (k.rfind("--", 0) == 0) {
            if (i + 1 >= argc) return usage();
            if (k == "--round") rounds.push_back(argv[++i]);
            else a[k] = argv[++i];
        } else pos.push_back(k);
    }
    VisionStore st;
    std::string err;
    int dim = a.count("--dim") ? atoi(a["--dim"].c_str()) : 0;
    if (a.count("--vision")) {
        if (!st.open(a["--vision"], err)) {
            fprintf(stderr, "dsv4_vision_ref: %s\n", err.c_str());
            return 2;
        }
        dim = st.geo().out;
    }
    if (cmd == "encode") {
        int w = 0, h = 0;
        if (!a.count("--vision") || !a.count("--rgb") || !a.count("--out") || sscanf(a["--size"].c_str(), "%dx%d", &w, &h) != 2) return usage();
        const std::string mode = a.count("--mode") ? a["--mode"] : "exact";
        RefOpt o;
        if (mode == "engine") o = RefOpt::engine();
        else if (mode == "bf16") o = RefOpt::bf16();
        else if (mode != "exact") return usage();
        for (const std::string& r : rounds) {
            const size_t eq = r.find('=');
            RefOpt::Round v;
            if (eq == std::string::npos || !round_of(r.substr(eq + 1), v)) return usage();
            const std::string p = r.substr(0, eq);
            if (p == "norm") o.norm = v;
            else if (p == "qkv") o.qkv = v;
            else if (p == "attn_out") o.attn_out = v;
            else if (p == "mlp") o.mlp = v;
            else if (p == "aligner") o.aligner = v;
            else return usage();
        }
        if (a.count("--attn")) {
            const std::string& s = a["--attn"];
            if (s == "plain") o.attn = RefOpt::PLAIN;
            else if (s == "bf16") o.attn = RefOpt::NORM_BF16;
            else if (s == "fused") o.attn = RefOpt::FUSED;
            else return usage();
        }
        o.float_sums = a.count("--float-sums") != 0;
        o.threads = a.count("--threads") ? atoi(a["--threads"].c_str()) : 0;
        std::vector<uint8_t> rgb;
        if (!read_file(a["--rgb"], rgb) || w <= 0 || h <= 0 || rgb.size() != (size_t)w * (size_t)h * 3) {
            fprintf(stderr, "dsv4_vision_ref: %s is not %d x %d x 3 bytes\n", a["--rgb"].c_str(), w, h);
            return 2;
        }
        std::vector<uint16_t> rows;
        if (!ref_encode(st, w, h, rgb.data(), o, rows, err)) {
            fprintf(stderr, "dsv4_vision_ref: %s\n", err.c_str());
            return 2;
        }
        FILE* f = fopen(a["--out"].c_str(), "wb");
        if (f == nullptr || fwrite(rows.data(), 2, rows.size(), f) != rows.size() || fclose(f) != 0) {
            fprintf(stderr, "dsv4_vision_ref: cannot write %s\n", a["--out"].c_str());
            return 2;
        }
        printf("%s: %zu rows of %d (%s)\n", a["--out"].c_str(), rows.size() / (size_t)dim, dim, mode.c_str());
        return 0;
    }
    if (cmd == "compare") {
        std::vector<uint16_t> x, y;
        RowStats s;
        if (pos.size() != 2 || dim <= 0) return usage();
        if (!read_rows(pos[0], x) || !read_rows(pos[1], y)) return 2;
        if (!row_cosines(x, y, dim, s)) {
            fprintf(stderr, "dsv4_vision_ref: the two files are not the same number of rows of %d\n", dim);
            return 2;
        }
        print_stats("cosine", s);
        return 0;
    }
    if (cmd == "gate") {
        std::vector<uint16_t> e, m, o;
        RowStats sm, so;
        if (!a.count("--exact") || !a.count("--mine") || !a.count("--other") || dim <= 0) return usage();
        if (!read_rows(a["--exact"], e) || !read_rows(a["--mine"], m) || !read_rows(a["--other"], o)) return 2;
        if (!row_cosines(m, e, dim, sm) || !row_cosines(o, e, dim, so)) {
            fprintf(stderr, "dsv4_vision_ref: the files are not the same number of rows of %d\n", dim);
            return 2;
        }
        print_stats("mine against the reference", sm);
        print_stats("other against the reference", so);
        std::string why;
        const double mean = a.count("--min-mean") ? atof(a["--min-mean"].c_str()) : 0.999;
        const double slack = a.count("--slack") ? atof(a["--slack"].c_str()) : 0.005;
        if (tower_gate(sm, so, why, mean, slack)) {
            printf("TOWER GATE PASS\n");
            return 0;
        }
        printf("TOWER GATE FAIL: %s\n", why.c_str());
        return 1;
    }
    return usage();
}
