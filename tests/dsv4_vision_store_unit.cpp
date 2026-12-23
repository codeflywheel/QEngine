// [dsv4-vision] CPU-only unit test of the vision container reader (src/dsv4/dsv4_vision_store.h): vision.json (config +
// tensor index) and vision.bin, on a tiny tower written here. The error paths: a missing file, a broken index, a config
// key that is not there, a tensor that is missing / of another shape / of an unknown dtype / past the end of the file
// (a partial download), a geometry the tower does not cover. No GPU, no model.
#include "dsv4/dsv4_vision_store.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

using namespace dsv4vis;

static int fails = 0;
#define EXPECT(c)                                                                            \
    do {                                                                                     \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } \
    } while (0)

struct T {
    std::string name, dtype;
    std::vector<long> shape;
};
struct Tiny {   // a tower of 2 blocks: dim 8, 2 heads of 4, inter 6, patch 2, merge 3, LLM width 16
    int layers = 2, dim = 8, heads = 2, inter = 6, patch = 2, merge = 3, out = 16;
    int max_tokens = 64, min_pixels = 16, image_token = 77;
    std::vector<T> ts;
    std::string config;
    long cut = 0;         // bytes left out at the end of vision.bin
    Tiny() {
        ts.push_back({"aligner.w1.bias", "BF16", {out}});
        ts.push_back({"aligner.w1.weight", "BF16", {out, (long)dim * merge * merge}});
        ts.push_back({"aligner.w2.bias", "BF16", {out}});
        ts.push_back({"aligner.w2.weight", "BF16", {out, out}});
        for (int l = 0; l < layers; l++) {
            const std::string b = "vision.blocks." + std::to_string(l) + ".";
            ts.push_back({b + "attn.wo.bias", "BF16", {dim}});
            ts.push_back({b + "attn.wo.weight", "BF16", {dim, dim}});
            ts.push_back({b + "attn.wqkv.bias", "BF16", {3L * dim}});
            ts.push_back({b + "attn.wqkv.weight", "BF16", {3L * dim, dim}});
            ts.push_back({b + "mlp.w1.weight", "BF16", {2L * inter, dim}});
            ts.push_back({b + "mlp.w2.weight", "BF16", {dim, inter}});
            ts.push_back({b + "norm1.weight", "BF16", {dim}});
            ts.push_back({b + "norm2.weight", "BF16", {dim}});
        }
        ts.push_back({"vision.norm.weight", "BF16", {dim}});
        ts.push_back({"vision.patch_embed.proj.bias", "BF16", {dim}});
        ts.push_back({"vision.patch_embed.proj.weight", "BF16", {dim, 3L * patch * patch}});
        ts.push_back({"image_start", "BF16", {out}});
        ts.push_back({"image_newline", "BF16", {out}});
        ts.push_back({"image_end", "BF16", {out}});
        set_config();
    }
    void set_config() {
        config = "\"vision.num_hidden_layers\": " + std::to_string(layers) + ", \"vision.hidden_size\": " + std::to_string(dim) +
                 ", \"vision.num_attention_heads\": " + std::to_string(heads) + ", \"vision.intermediate_size\": " +
                 std::to_string(inter) + ", \"vision.patch_size\": " + std::to_string(patch) +
                 ", \"vision.rope_theta\": 10000, \"vision.downsample_ratio\": " + std::to_string(merge) +
                 ", \"vision.max_image_tokens\": " + std::to_string(max_tokens) + ", \"vision.min_pixels\": " +
                 std::to_string(min_pixels) + ", \"image_token_id\": " + std::to_string(image_token);
    }
    // writes dir/vision.json + dir/vision.bin; tensor i's values are i + 1 (as BF16 bit patterns, for the read check)
    void write(const std::string& dir) const {
        std::string j = "{\"from\": \"test\", \"config\": {" + config + "}, \"tensors\": [";
        std::vector<uint16_t> bin;
        for (size_t i = 0; i < ts.size(); i++) {
            size_t ne = 1;
            std::string sh;
            for (size_t k = 0; k < ts[i].shape.size(); k++) {
                ne *= (size_t)ts[i].shape[k];
                sh += (k ? ", " : "") + std::to_string(ts[i].shape[k]);
            }
            j += std::string(i ? ", " : "") + "[\"" + ts[i].name + "\", \"" + ts[i].dtype + "\", " + std::to_string(bin.size() * 2) +
                 ", " + std::to_string(ne * 2) + ", [" + sh + "]]";
            bin.insert(bin.end(), ne, (uint16_t)(i + 1));
        }
        j += "]}";
        std::ofstream(dir + "/vision.json") << j;
        std::ofstream b(dir + "/vision.bin", std::ios::binary);
        b.write((const char*)bin.data(), (std::streamsize)(bin.size() * 2 - cut));
    }
};

static std::string tmpdir() {
    char t[] = "./dsv4_vision_store_XXXXXX";
    const char* d = mkdtemp(t);
    if (!d) { perror("mkdtemp"); exit(2); }
    return d;
}
static void rm(const std::string& d) {
    unlink((d + "/vision.json").c_str());
    unlink((d + "/vision.bin").c_str());
    rmdir(d.c_str());
}
// open a container changed by `edit`; returns the error ("" = it opened)
static std::string open_with(const std::function<void(Tiny&)>& edit, const std::function<void(const std::string&)>& after = nullptr) {
    Tiny t;
    edit(t);
    const std::string d = tmpdir();
    t.write(d);
    if (after) after(d);
    VisionStore s;
    std::string err;
    const bool ok = s.open(d, err);
    rm(d);
    EXPECT(ok == err.empty());
    return err;
}
static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

int main() {
    {   // the good container: geometry from its config, every tensor readable
        Tiny t;
        const std::string d = tmpdir();
        t.write(d);
        VisionStore s;
        std::string err;
        EXPECT(s.open(d, err) && err.empty());
        const Geo& g = s.geo();
        EXPECT(g.layers == 2 && g.dim == 8 && g.heads == 2 && g.inter == 6 && g.patch == 2 && g.merge == 3 && g.out == 16);
        EXPECT(g.max_tokens == 64 && g.min_pixels == 16 && g.image_token == 77 && g.theta == 10000.f);
        const VisTensor* w = s.find("vision.blocks.1.mlp.w1.weight");
        EXPECT(w && w->shape.size() == 2 && w->shape[0] == 12 && w->shape[1] == 8 && w->nbytes == 12 * 8 * 2);
        EXPECT(s.find("no.such.tensor") == nullptr);
        const uint16_t* p = s.get("aligner.w1.weight", {16, 72}, err);   // tensor 1: values 2
        EXPECT(p && p[0] == 2 && p[16 * 72 - 1] == 2);
        EXPECT(s.get("aligner.w1.weight", {72, 16}, err) == nullptr && has(err, "aligner.w1.weight"));
        EXPECT(s.get("image_end", {16}, err) != nullptr && s.get("image_end", {16}, err)[15] == (uint16_t)t.ts.size());
        EXPECT(s.bytes() > 0);
        s.close();
        EXPECT(s.find("image_end") == nullptr);
        rm(d);
    }
    {   // no container at all
        VisionStore s;
        std::string err;
        EXPECT(!s.open("./no_such_vision_dir", err) && has(err, "vision.json"));
    }
    // vision.bin shorter than the index says: a partial download
    EXPECT(has(open_with([](Tiny& t) { t.cut = 10; }), "past the end"));
    // a broken index
    EXPECT(!open_with([](Tiny&) {}, [](const std::string& d) { std::ofstream(d + "/vision.json") << "{\"config\": {"; }).empty());
    EXPECT(has(open_with([](Tiny&) {}, [](const std::string& d) { std::ofstream(d + "/vision.json") << "{\"config\": {}}"; }), "tensors"));
    // vision.bin missing
    EXPECT(has(open_with([](Tiny&) {}, [](const std::string& d) { unlink((d + "/vision.bin").c_str()); }), "vision.bin"));
    // a config key that is not there (no built-in default stands in for it)
    EXPECT(has(open_with([](Tiny& t) { t.config = t.config.substr(0, t.config.rfind(", \"image_token_id\"")); }), "image_token_id"));
    EXPECT(has(open_with([](Tiny& t) { t.config.replace(t.config.find("vision.patch_size"), 17, "vision.patch_sizeX"); }), "vision.patch_size"));
    // a tensor that is not there
    EXPECT(has(open_with([](Tiny& t) { t.ts.pop_back(); }), "image_end"));
    EXPECT(has(open_with([](Tiny& t) { t.ts.erase(t.ts.begin() + 5); }), "vision.blocks.0.attn.wo.weight"));
    // another shape than the config's
    EXPECT(has(open_with([](Tiny& t) { t.ts[3].shape = {16, 8}; }), "aligner.w2.weight"));
    EXPECT(has(open_with([](Tiny& t) { t.ts[0].shape = {8}; }), "aligner.w1.bias"));
    // an unknown dtype
    EXPECT(has(open_with([](Tiny& t) { t.ts[7].dtype = "F32"; }), "dtype"));
    // bytes that do not match the shape
    EXPECT(has(open_with([](Tiny&) {}, [](const std::string& d) {
        std::ifstream in(d + "/vision.json");
        std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const size_t at = j.find("\"aligner.w1.bias\", \"BF16\", 0, 32");
        EXPECT(at != std::string::npos);
        j.replace(at, 32, "\"aligner.w1.bias\", \"BF16\", 0, 30");
        std::ofstream(d + "/vision.json") << j;
    }), "bytes"));
    // geometries the tower does not cover: heads that do not divide the width, a head size the rotary cannot split in 4
    EXPECT(has(open_with([](Tiny& t) { t.heads = 3; t.set_config(); }), "geometry"));
    EXPECT(has(open_with([](Tiny& t) { t.heads = 4; t.set_config(); }), "geometry"));   // heads of 2
    EXPECT(has(open_with([](Tiny& t) { t.layers = 0; t.set_config(); }), "geometry"));
    EXPECT(has(open_with([](Tiny& t) { t.max_tokens = 4; t.set_config(); }), "geometry"));
    EXPECT(has(open_with([](Tiny& t) { t.image_token = -1; t.set_config(); }), "geometry"));
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("dsv4_vision_store_unit: ok\n");
    return 0;
}
