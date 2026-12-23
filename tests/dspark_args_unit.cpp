// CPU-only unit test of the C API's argument parser (src/dsv4/dsv4_capi_args.h capi_parse, the string dsv4_create
// gets from the server) for the DSpark drafter flags: [dsv4-dspark-iq] --dspark-iq and --dspark-name are taken, their
// bad values are refused with the reason, and without them the options are v2.4.0's; [dsv4-dspark-n] --dspark-n (the
// block length dsv4_run always had) is taken too, so a server can set it through --engine-args.
// dsv4.h includes the CUDA headers: built with the host-only stand-ins of tests/cuda_stub (no toolkit needed):
//   g++ -std=c++20 -O1 -Isrc -Itests/cuda_stub tests/dspark_args_unit.cpp -o /tmp/dau && /tmp/dau
#include <cstdio>
#include <string>

#include "dsv4/dsv4_capi_args.h"

using namespace dsv4;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)
static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

struct Res {
    bool ok;
    Options o;
    std::string err;
};
static Res run(const char* args) {
    Res r;
    r.ok = capi_parse(args, r.o, r.err);
    return r;
}

int main() {
    // defaults: no drafter flag -> the native i-quant path off, no named drafter, nothing set by the loader yet
    Res r = run("--gguf /m/Maya-S --ctx 32768 --dspark 1");
    EXPECT(r.ok && r.err.empty() && r.o.gguf_model == "/m/Maya-S" && r.o.dspark == 1);
    EXPECT(r.o.dspark_iq == 0 && r.o.dspark_name.empty() && r.o.dspark_xf == 0 && r.o.dspark_cb3_name.empty());
    EXPECT(r.o.dspark_dir.empty() && r.o.dspark_cb3 == 1);
    {
        const Options o;   // the struct's own defaults (dsv4_run starts from them too)
        EXPECT(o.dspark_iq == 0 && o.dspark_name.empty() && o.dspark_xf == 0 && o.dspark_cb3_name.empty());
    }
    // the flags
    r = run("--gguf /m --dspark 1 --dspark-name dspark-xs2 --dspark-iq 1");
    EXPECT(r.ok && r.o.dspark_name == "dspark-xs2" && r.o.dspark_iq == 1 && r.o.dspark == 1 && r.o.dspark_xf == 0);
    r = run("--gguf /m --dspark-iq 1");   // the flag alone: taken (the loader says what it found)
    EXPECT(r.ok && r.o.dspark_iq == 1 && r.o.dspark_name.empty());
    r = run("--gguf /m --dspark-iq 1 --dspark-iq 0");   // the last one wins, as every other flag
    EXPECT(r.ok && r.o.dspark_iq == 0);
    r = run("--gguf /m --dspark-name dspark --dspark-dir /d --dspark 0");
    EXPECT(r.ok && r.o.dspark_name == "dspark" && r.o.dspark_dir == "/d" && r.o.dspark == 0 && r.o.dspark_iq == 0);
    // bad values: refused with the reason, nothing half-set
    for (const char* v : {"2", "-1", "yes", "on", "01", "1x"}) {
        r = run((std::string("--gguf /m --dspark-iq ") + v).c_str());
        EXPECT(!r.ok && has(r.err, "--dspark-iq") && has(r.err, "0 or 1") && r.o.dspark_iq == 0);
    }
    r = run("--gguf /m --dspark-iq");
    EXPECT(!r.ok && has(r.err, "missing value for --dspark-iq"));
    r = run("--gguf /m --dspark-name");
    EXPECT(!r.ok && has(r.err, "missing value for --dspark-name"));
    r = run("--gguf /m --dspark-name ../dspark-xs2");
    EXPECT(!r.ok && has(r.err, "--dspark-name") && has(r.err, "no path") && r.o.dspark_name.empty());
    r = run("--gguf /m --dspark-name /abs/dspark-xs2");
    EXPECT(!r.ok && has(r.err, "no path"));
    r = run("--gguf /m --dspark-name dspark-xs2.json");
    EXPECT(!r.ok && has(r.err, "without .json") && r.o.dspark_name.empty());
    r = run("--gguf /m --dspark-name dspark-xs2.bin");
    EXPECT(!r.ok && has(r.err, "without .bin"));
    r = run("--gguf /m --dspark-name ..");
    EXPECT(!r.ok && has(r.err, "--dspark-name"));
    // no other spelling is taken, and the rest of the parser is as it was
    r = run("--gguf /m --dspark-scan 1");
    EXPECT(!r.ok && has(r.err, "unknown argument --dspark-scan"));
    r = run("--gguf /m --dspark_iq 1");
    EXPECT(!r.ok && has(r.err, "unknown argument"));
    r = run("--dspark-iq 1");
    EXPECT(!r.ok && has(r.err, "--gguf DIR is required"));
    r = run("--gguf /m --drop-w 2");
    EXPECT(!r.ok && has(r.err, "--drop-w"));
    r = run("--gguf /m --cache-dir /c --profile learned --dspark-tau 0.5 --cpu-threads 8 --tier-reset 1");
    EXPECT(r.ok && r.o.cache_dir == "/c" && r.o.profile == "learned" && r.o.dspark_tau == 0.5f && r.o.cpu_threads == 8);
    // [dsv4-dspark-n] --dspark-n 1..5: drafts verified per pass (default 5); --dspark-tau was there already
    r = run("--gguf /m");
    EXPECT(r.ok && r.o.dspark_n == 5 && r.o.dspark_tau == 0.f);   // (the struct's defaults; dsv4_create sets its own tau)
    for (int n = 1; n <= 5; n++) {
        r = run(("--gguf /m --dspark-n " + std::to_string(n)).c_str());
        EXPECT(r.ok && r.err.empty() && r.o.dspark_n == n);
    }
    r = run("--gguf /m --dspark-n 3 --dspark-tau 0.3 --dspark-name dspark-xs2 --dspark-iq 1");
    EXPECT(r.ok && r.o.dspark_n == 3 && r.o.dspark_tau == 0.3f && r.o.dspark_name == "dspark-xs2" && r.o.dspark_iq == 1);
    r = run("--gguf /m --dspark-n 2 --dspark-n 4");
    EXPECT(r.ok && r.o.dspark_n == 4);
    // a value the engine would silently clamp (or read as 0) is refused with the range, nothing half-set
    for (const char* v : {"0", "6", "-1", "32", "x", "3.5", "3x", "+3", " ", "03", "999999999999"}) {
        r = run((std::string("--gguf /m --dspark-n ") + v).c_str());
        if (std::string(v) == " ") { EXPECT(!r.ok && has(r.err, "missing value for --dspark-n")); continue; }
        EXPECT(!r.ok && has(r.err, "--dspark-n") && has(r.err, "1 to 5") && r.o.dspark_n == 5);
    }
    r = run("--gguf /m --dspark-n");
    EXPECT(!r.ok && has(r.err, "missing value for --dspark-n"));
    if (fails) { fprintf(stderr, "dspark_args_unit: %d failure(s)\n", fails); return 1; }
    printf("dspark_args_unit: ok\n");
    return 0;
}
