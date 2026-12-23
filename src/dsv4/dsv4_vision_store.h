#pragma once
// [dsv4-vision] the vision container of a DeepSeek-V4.1 model: vision.json (the tower's config and an index of its
// tensors: name, dtype, offset, bytes, shape - the layout of the DSpark drafter's container) + vision.bin (the tensors,
// BF16, mapped read-only). CPU only (unit test tests/dsv4_vision_store_unit.cpp). open() checks everything the tower
// will read: every config key (no built-in default stands in for one), every tensor's dtype, size and shape against the
// config, and that the file holds its bytes (a partial download is an error here, not a fault at the first picture).
#include "../json.h"
#include "dsv4_vision_plan.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <map>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dsv4vis {

struct VisTensor {
    std::string dtype;
    size_t off = 0, nbytes = 0;
    std::vector<int64_t> shape;
};

class VisionStore {
public:
    VisionStore() = default;
    VisionStore(const VisionStore&) = delete;
    VisionStore& operator=(const VisionStore&) = delete;
    ~VisionStore() { close(); }

    // dir/vision.json + dir/vision.bin; false: err says why (nothing stays open)
    bool open(const std::string& dir, std::string& err) {
        close();
        if (load(dir, err)) return true;
        close();
        return false;
    }
    void close() {
        if (map_ != nullptr) munmap((void*)map_, size_);
        map_ = nullptr;
        size_ = 0;
        ts_.clear();
        geo_ = Geo();
    }
    const Geo& geo() const { return geo_; }
    size_t bytes() const { return size_; }
    const VisTensor* find(const std::string& name) const {
        auto it = ts_.find(name);
        return it == ts_.end() ? nullptr : &it->second;
    }
    const uint16_t* data(const VisTensor& t) const { return (const uint16_t*)(map_ + t.off); }
    // the BF16 values of `name`, whose shape must be `shape`; nullptr: err says why
    const uint16_t* get(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const VisTensor* t = find(name);
        if (t == nullptr) {
            err = "vision: " + name + " is not in the container";
            return nullptr;
        }
        if (t->shape != std::vector<int64_t>(shape)) {
            err = "vision: " + name + " has the shape " + shape_str(t->shape) + ", the config needs " +
                  shape_str(std::vector<int64_t>(shape));
            return nullptr;
        }
        return data(*t);
    }
    // every tensor the tower reads, with the shape the config gives it
    static std::vector<std::pair<std::string, std::vector<int64_t>>> wanted(const Geo& g) {
        const int64_t D = g.dim, I = g.inter, P = g.patch, M = g.merge, O = g.out;
        std::vector<std::pair<std::string, std::vector<int64_t>>> w = {
            {"vision.patch_embed.proj.weight", {D, 3 * P * P}}, {"vision.patch_embed.proj.bias", {D}},
            {"vision.norm.weight", {D}},                        {"aligner.w1.weight", {O, D * M * M}},
            {"aligner.w1.bias", {O}},                           {"aligner.w2.weight", {O, O}},
            {"aligner.w2.bias", {O}},                           {"image_start", {O}},
            {"image_newline", {O}},                             {"image_end", {O}}};
        for (int l = 0; l < g.layers; l++) {
            const std::string b = "vision.blocks." + std::to_string(l) + ".";
            w.push_back({b + "norm1.weight", {D}});
            w.push_back({b + "norm2.weight", {D}});
            w.push_back({b + "attn.wqkv.weight", {3 * D, D}});
            w.push_back({b + "attn.wqkv.bias", {3 * D}});
            w.push_back({b + "attn.wo.weight", {D, D}});
            w.push_back({b + "attn.wo.bias", {D}});
            w.push_back({b + "mlp.w1.weight", {2 * I, D}});
            w.push_back({b + "mlp.w2.weight", {D, I}});
        }
        return w;
    }

private:
    static std::string shape_str(const std::vector<int64_t>& s) {
        std::string o = "[";
        for (size_t i = 0; i < s.size(); i++) o += (i ? ", " : "") + std::to_string(s[i]);
        return o + "]";
    }
    bool load(const std::string& dir, std::string& err) {
        const std::string jp = dir + "/vision.json", bp = dir + "/vision.bin";
        std::ifstream in(jp, std::ios::binary);
        if (!in) {
            err = "vision: cannot open " + jp + ": " + strerror(errno);
            return false;
        }
        std::stringstream ss;
        ss << in.rdbuf();
        Json j;
        try {
            j = Json::parse(ss.str());
        } catch (const std::exception& ex) {
            err = "vision: " + jp + ": " + ex.what();
            return false;
        }
        if (j.type != Json::Obj || !j.has("config") || j["config"].type != Json::Obj) {
            err = "vision: " + jp + " has no config";
            return false;
        }
        if (!j.has("tensors") || j["tensors"].type != Json::Arr) {
            err = "vision: " + jp + " has no tensors index";
            return false;
        }
        const Json& c = j["config"];
        auto num = [&](const char* k, double* v) {
            if (!c.has(k) || c[k].type != Json::Num) {
                err = "vision: " + jp + ": config key " + k + " is missing";
                return false;
            }
            *v = c[k].num;
            return true;
        };
        double layers, dim, heads, inter, patch, theta, merge, maxtok, minpx, tok;
        if (!num("vision.num_hidden_layers", &layers) || !num("vision.hidden_size", &dim) ||
            !num("vision.num_attention_heads", &heads) || !num("vision.intermediate_size", &inter) ||
            !num("vision.patch_size", &patch) || !num("vision.rope_theta", &theta) ||
            !num("vision.downsample_ratio", &merge) || !num("vision.max_image_tokens", &maxtok) ||
            !num("vision.min_pixels", &minpx) || !num("image_token_id", &tok))
            return false;
        Geo g;
        g.layers = (int)layers, g.dim = (int)dim, g.heads = (int)heads, g.inter = (int)inter, g.patch = (int)patch;
        g.merge = (int)merge, g.max_tokens = (int)maxtok, g.min_pixels = (int)minpx, g.image_token = (int)tok;
        g.theta = (float)theta;
        const int hd = g.heads > 0 ? g.dim / g.heads : 0;
        if (g.layers <= 0 || g.layers > 1024 || g.dim <= 0 || g.heads <= 0 || hd * g.heads != g.dim || hd % 4 != 0 ||
            g.inter <= 0 || g.patch <= 0 || g.merge <= 0 || g.max_tokens < 5 || g.min_pixels < 0 || g.image_token < 0 ||
            !(g.theta > 1.f)) {
            err = "vision: " + jp + ": geometry not covered (" + std::to_string(g.layers) + " layers, width " +
                  std::to_string(g.dim) + ", " + std::to_string(g.heads) + " heads, patch " + std::to_string(g.patch) +
                  ", merge " + std::to_string(g.merge) + ", " + std::to_string(g.max_tokens) + " tokens, image token " +
                  std::to_string(g.image_token) + ")";
            return false;
        }
        const int fd = ::open(bp.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "vision: cannot open " + bp + ": " + strerror(errno);
            return false;
        }
        struct stat sb;
        if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
            err = "vision: " + bp + " is empty or unreadable";
            ::close(fd);
            return false;
        }
        void* m = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) {
            err = "vision: mmap " + bp + ": " + strerror(errno);
            return false;
        }
        map_ = (const uint8_t*)m;
        size_ = (size_t)sb.st_size;
        for (const Json& t : j["tensors"].arr) {
            if (t.type != Json::Arr || t.arr.size() != 5 || t[0].type != Json::Str || t[1].type != Json::Str ||
                t[2].type != Json::Num || t[3].type != Json::Num || t[4].type != Json::Arr) {
                err = "vision: " + jp + ": a tensors entry is not [name, dtype, offset, bytes, shape]";
                return false;
            }
            VisTensor v;
            const std::string& name = t[0].str;
            v.dtype = t[1].str;
            if (t[2].num < 0 || t[3].num < 0) {
                err = "vision: " + name + ": negative offset or size";
                return false;
            }
            v.off = (size_t)t[2].num;
            v.nbytes = (size_t)t[3].num;
            size_t ne = 1;
            for (const Json& d : t[4].arr) {
                if (d.type != Json::Num || d.num < 1 || d.num > 1e9) {
                    err = "vision: " + name + ": bad shape";
                    return false;
                }
                v.shape.push_back((int64_t)d.num);
                ne *= (size_t)d.num;
                if (ne > ((size_t)1 << 40)) {
                    err = "vision: " + name + ": bad shape";
                    return false;
                }
            }
            if (v.dtype != "BF16") {
                err = "vision: " + name + ": dtype " + v.dtype + " (the tower reads BF16 tensors only)";
                return false;
            }
            if (v.nbytes != ne * 2) {
                err = "vision: " + name + ": " + std::to_string(v.nbytes) + " bytes for " + std::to_string(ne) + " BF16 values";
                return false;
            }
            if (v.off > size_ || v.nbytes > size_ - v.off) {
                err = "vision: " + name + " runs past the end of " + bp + " (" + std::to_string(size_) +
                      " bytes; a partial download?)";
                return false;
            }
            if (v.off % 2 != 0) {
                err = "vision: " + name + ": odd offset";
                return false;
            }
            ts_[name] = std::move(v);
        }
        // the LLM width: the aligner's output
        const VisTensor* a1 = find("aligner.w1.weight");
        if (a1 == nullptr || a1->shape.size() != 2) {
            err = "vision: aligner.w1.weight is not in the container";
            return false;
        }
        g.out = (int)a1->shape[0];
        for (const auto& w : wanted(g)) {
            const VisTensor* t = find(w.first);
            if (t == nullptr) {
                err = "vision: " + w.first + " is not in the container";
                return false;
            }
            if (t->shape != w.second) {
                err = "vision: " + w.first + " has the shape " + shape_str(t->shape) + ", the config needs " + shape_str(w.second);
                return false;
            }
        }
        geo_ = g;
        return true;
    }

    const uint8_t* map_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, VisTensor> ts_;
    Geo geo_;
};

}  // namespace dsv4vis
