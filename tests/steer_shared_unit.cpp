// CPU-only unit test of src/steer.h's "shared" form at DSV4 sizes (hidden 5120, 40 layers): a one-tensor
// control-vector GGUF (F32 direction.1, controlvector.layer_count 1) plus a sidecar {"dir": "shared", "mode": "project"}
// is one direction applied at every layer, in project mode with the sidecar scale folded in. [dsv4-refusal-direction]
// Standalone: g++ -std=c++20 -I src tests/steer_shared_unit.cpp -o /tmp/steer_shared_unit && /tmp/steer_shared_unit
#include "steer.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

static int fails = 0;
#define EXPECT(c)                                                                          \
    do {                                                                                   \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

static const int H = 5120, LAYERS = 40;

static void put32(std::string& s, uint32_t v) { s.append((const char*)&v, 4); }
static void put64(std::string& s, uint64_t v) { s.append((const char*)&v, 8); }
static void putstr(std::string& s, const std::string& v) { put64(s, v.size()); s += v; }

// a GGUF v3 control vector: general.architecture, controlvector.layer_count, one F32 tensor direction.1 [n]
static std::string make_gguf(uint32_t n, const std::vector<float>& dir, uint32_t layer_count = 1, const std::string& arch = "controlvector") {
    std::string s = "GGUF";
    put32(s, 3);
    put64(s, 1);  // tensors
    put64(s, 2);  // kv
    putstr(s, "general.architecture"); put32(s, 8); putstr(s, arch);
    putstr(s, "controlvector.layer_count"); put32(s, 4); put32(s, layer_count);
    putstr(s, "direction.1"); put32(s, 1); put64(s, n); put32(s, 0); put64(s, 0);
    while (s.size() % 32) s += '\0';
    s.append((const char*)dir.data(), dir.size() * 4);
    return s;
}
static void write(const std::string& p, const std::string& d) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) { perror(p.c_str()); exit(2); }
    fwrite(d.data(), 1, d.size(), f);
    fclose(f);
}
static std::string sidecar(const std::string& sha, int hidden = H) {
    return "{\"name\": \"refusal\", \"mode\": \"project\", \"dir\": \"shared\", \"scale\": 1.375, \"hidden_size\": " + std::to_string(hidden) +
           ", \"direction\": \"difference of means, fitted at one layer\", \"effects\": {\"intended\": \"removes refusals\"}" +
           (sha.empty() ? "" : ", \"vector_file_sha256\": \"" + sha + "\"") + "}";
}
static bool refused(const std::string& file, const std::string& meta, int hidden, const std::string& needle) {
    try { qsteer::steer_load(file, meta, hidden, LAYERS, ""); } catch (std::runtime_error& e) {
        const bool ok = std::string(e.what()).find(needle) != std::string::npos;
        if (!ok) fprintf(stderr, "  refused with: %s\n", e.what());
        return ok;
    }
    return false;
}

int main() {
    char tmpl[] = "steer_shared_XXXXXX";
    if (!mkdtemp(tmpl)) { perror("mkdtemp"); return 2; }
    const std::string d = tmpl;
    std::vector<float> dir(H);
    double n2 = 0;
    for (int i = 0; i < H; i++) { dir[i] = sinf(0.37f * i) + 0.25f; n2 += (double)dir[i] * dir[i]; }
    for (auto& x : dir) x /= (float)sqrt(n2);
    // not a .gguf name on purpose: QE_STEER takes any file name (the content decides), the sidecar is then <file>.json
    const std::string f = d + "/refusal-direction.bin", meta = d + "/side.json";
    const std::string bytes = make_gguf(H, dir);
    write(f, bytes);
    const std::string sha = qsteer::steer_detail::sha256(bytes);

    {   // loads as the shared form: every layer 0..39, project, scale 1.375
        write(meta, sidecar(sha));
        qsteer::SteerSpec v = qsteer::steer_load(f, meta, H, LAYERS, "");
        EXPECT(v.shared && v.mode == 1);
        EXPECT(v.flo == 0 && v.fhi == LAYERS - 1 && v.lo == 0 && v.hi == LAYERS - 1);
        EXPECT(fabsf(v.scale - 1.375f) < 1e-6f && v.name == "refusal");
        EXPECT(v.w.size() == (size_t)2 * LAYERS * H);
        for (int L = 0; L < LAYERS; L++) {   // project w: |w|^2 = scale, along the file direction, identical at every layer
            const float* w = v.w.data() + ((size_t)1 * LAYERS + L) * H;
            double nn = 0, dot = 0;
            for (int i = 0; i < H; i++) { nn += (double)w[i] * w[i]; dot += (double)w[i] * dir[i]; }
            EXPECT(fabs(nn - 1.375) < 1e-4);
            EXPECT(fabs(dot - sqrt(1.375)) < 1e-4);
            EXPECT(memcmp(w, v.w.data() + ((size_t)1 * LAYERS) * H, H * 4) == 0);
        }
        // applying the folded w to y gives y - 1.375 (y.dir) dir, the ablation of a directional-ablation vector
        std::vector<float> y(H);
        for (int i = 0; i < H; i++) y[i] = cosf(0.11f * i);
        const float* w = v.w.data() + ((size_t)1 * LAYERS + 7) * H;
        double yw = 0, yd = 0;
        for (int i = 0; i < H; i++) { yw += (double)y[i] * w[i]; yd += (double)y[i] * dir[i]; }
        for (int i = 0; i < H; i++) EXPECT(fabs((y[i] - yw * w[i]) - (y[i] - 1.375 * yd * dir[i])) < 1e-4);
        // ARITHMETIC ONLY (this block runs no engine code): the algebra behind k_steer_post (src/dsv4/dsv4_kernels.cuh),
        // which acts after the FFN post: h_k = comb.h + post_k y, then h_k -= post_k (y . w) w. On the folded w that equals
        // the post of the projected output, post_k (y - 1.375 (y . dir) dir), i.e. the write projected before it enters the
        // 4 mHC streams. Whether the kernel does this is a GPU check (the same prompts greedy, against another engine's
        // ablation), not this test.
        {
            const float post[4] = {0.9f, 1.3f, 0.2f, 0.55f};
            std::vector<double> base(H);
            for (int i = 0; i < H; i++) base[i] = sin(0.05 * i);   // comb^T h of one stream
            for (int k = 0; k < 4; k++) {
                const double c = post[k] * yw;
                for (int i = 0; i < H; i += 97) {
                    const double after_post = base[i] + post[k] * y[i];
                    const double kernel = after_post - c * w[i];
                    const double projected = base[i] + post[k] * (y[i] - 1.375 * yd * dir[i]);
                    EXPECT(fabs(kernel - projected) < 1e-4);
                }
            }
        }
        // add mode (not the default) keeps its own default scale 1: the plain direction
        const float* a = v.w.data() + 3 * (size_t)H;
        EXPECT(fabsf(a[17] - dir[17]) < 1e-6f);
        // the default selection of a request is project over 0..39 at scale 1
        qsteer::SteerSel sel;
        std::vector<qsteer::SteerSpec> vs{v};
        EXPECT(qsteer::steer_select(vs, 0, -2, 1.f, -1, -1, -1, &sel) == 0);
        EXPECT(sel.on() && sel.mode == 1 && sel.lo == 0 && sel.hi == LAYERS - 1 && sel.scale == 1.f);
        EXPECT(qsteer::steer_select(vs, 0, 0, 1.f, 1, 0, LAYERS, &sel) == -1);   // layer 40 is not a layer
    }
    {   // QE_STEER + QE_STEER_META: the lone vector is the server default
        setenv("QE_STEER", f.c_str(), 1);
        setenv("QE_STEER_META", meta.c_str(), 1);
        unsetenv("QE_STEER_DIR"); unsetenv("QE_STEER_DEFAULT");
        int def = -2;
        auto vs = qsteer::steer_load_env(H, LAYERS, "", &def);
        EXPECT(vs.size() == 1 && def == 0 && vs[0].shared);
        const std::string info = qsteer::steer_info_json(vs, def);
        EXPECT(info.find("\"default\": \"refusal\"") != std::string::npos);
        EXPECT(info.find("\"layers\": [0, 39]") != std::string::npos);
        unsetenv("QE_STEER"); unsetenv("QE_STEER_META");
    }
    {   // refusals
        write(meta, sidecar(sha, 4096));
        EXPECT(refused(f, meta, H, "another checkpoint"));   // the sidecar names another hidden size
        write(meta, sidecar(sha));
        EXPECT(refused(f, meta, 4096, "another checkpoint"));   // the engine's hidden size differs
        const std::string small = d + "/small.bin";
        write(small, make_gguf(4096, std::vector<float>(4096, 0.01f)));
        write(meta, sidecar(""));
        EXPECT(refused(small, meta, H, "has 4096 values, hidden size 5120"));   // tensor of another width
        write(meta, sidecar(std::string(64, '0')));
        EXPECT(refused(f, meta, H, "sha256"));   // wrong sha256
        write(meta, sidecar(sha));
        const std::string two = d + "/two.bin";
        write(two, make_gguf(H, dir, 2));
        EXPECT(refused(two, meta, H, "layer_count 1"));   // shared needs layer_count 1
        const std::string notcv = d + "/notcv.bin";
        write(notcv, make_gguf(H, dir, 1, "llama"));
        EXPECT(refused(notcv, meta, H, "controlvector"));
        EXPECT(refused(d + "/missing.bin", meta, H, "cannot open"));
    }
    system(("rm -rf " + d).c_str());
    if (fails) { fprintf(stderr, "%d failures\n", fails); return 1; }
    printf("steer_shared_unit: ok\n");
    return 0;
}
