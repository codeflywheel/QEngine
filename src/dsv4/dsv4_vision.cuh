#pragma once
// [dsv4-vision] DeepSeek-V4.1's vision tower on one GPU (the reference: inference/vision.py of the model repository):
//   patches (patch x patch RGB, scaled to [-1, 1]) -> Linear(3 patch^2 -> dim)
//   `layers` blocks: x += wo(attn(rmsnorm(x))) (full bidirectional attention over the picture's patches, a 2D rotary on
//                    q and k: the first half of each head's frequencies turns with the patch row, the second with its
//                    column);  x += w2(silu(gate) * up) with gate | up = w1(rmsnorm(x))
//   rmsnorm, then the aligner: each merge x merge block of patches (zero-padded at the right and bottom) as one row,
//   Linear(dim merge^2 -> out), GELU, Linear(out -> out): one LLM embedding row per block, in reading order.
// The geometry is the container's (dsv4_vision_store.h): nothing here knows a model's sizes.
//
// Memory: load() takes everything the tower will ever use on its card, once: the weights (resident mode: all of them,
// the matrices turned from the container's BF16 into fp16, the same bytes; streamed mode: the small ones, the large
// matrices stay in pinned host memory as BF16 and pass through two slots, a block ahead of its use, converted there) and the work buffers of the largest picture. An encode allocates
// nothing, borrows nothing and leaves nothing behind, so the engine's own plan of the card sees one fixed number
// (device_bytes()) and an encode never touches the engine's state. That also makes an encode safe beside the engine's
// own work on the same card from another thread (the current device is a thread's own, the tower's streams, cuBLAS
// handle and workspace are its own, the engine captures its graphs in relaxed mode); encode() takes the tower's lock
// and hands the card one block at a time, so a device-wide synchronize of the engine waits for a block only.
//
// The linear layers are cuBLAS GEMMs (fp16 in, FP32 accumulation and output), the residual stream is FP32; what a
// layer reads is fp16, not the model's BF16 (the tower is sensitive to that rounding: dsv4_vision.cu, "Precision"). The
// attention is one fused kernel (flash style): per head and tile of queries it walks the keys in tiles on the tensor
// cores (fp16 operands, FP32 accumulation) with a running softmax, so no patches x patches score matrix exists.
//
// The streamed weights and the row kernels (patchify, add_rows, rmsnorm, silu_mul, unfold, bias_act) follow Project
// Maya's tower (src/ds4/ds4_vision.cu, v1.2.22; MIT License: the notice is in dsv4_vision.cu) as ported to this engine
// in upstream PR #159 (wannagoxuf); the resident mode, the dedicated buffers and the fused attention are this file's.
#include "dsv4_vision_plan.h"

#include <cstddef>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace dsv4vis {

class VisionStore;

class Tower {
public:
    Tower() = default;
    Tower(const Tower&) = delete;
    Tower& operator=(const Tower&) = delete;
    ~Tower();
    // the device memory load() takes for this geometry (the same number before and after the load)
    static size_t device_bytes(const Geo& g, bool resident);
    // "" = this geometry runs here, else why not
    static std::string covers(const Geo& g);
    // takes the device memory, reads the weights from the store (which may be closed afterwards) and runs one small
    // picture through the tower (every kernel and cuBLAS path loaded; its rows checked to be finite)
    bool load(const VisionStore& st, int device, bool resident, std::string& err);
    void release();
    bool loaded() const { return dev_ >= 0; }
    int device() const { return dev_; }
    bool resident() const { return resident_; }
    const Geo& geo() const { return g_; }
    size_t vram() const { return vram_; }       // device bytes held
    size_t host() const { return host_b_; }     // pinned host bytes held (streamed mode: the large matrices)
    // rgb: height x width x 3 bytes (row-major), both sides multiples of the patch size -> the aligner's rows
    // [n_h * n_w][out] as BF16 bits, reading order. false: err says why (the tower stays usable). ms: this encode's
    // time. Any thread, one encode at a time (the tower's buffers, streams and cuBLAS handle are one set: a second
    // caller waits); the calling thread's current device is put back. It uses nothing of the engine's, so the engine
    // may run its own work on the same card meanwhile.
    bool encode(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w, std::string& err,
                double* ms = nullptr);
    // the learned rows of a span's markers [out] BF16 bits: kind = ROW_START / ROW_NEWLINE / ROW_END
    const uint16_t* marker(int kind) const;
    std::atomic<long> encodes{0};            // (read by any thread; written under the encode lock)
    std::atomic<double> last_ms{0}, total_ms{0};

private:
    struct Lay;
    bool run(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w, std::string& err);
    std::mutex mu_;                     // one encode at a time
    Geo g_;
    int dev_ = -1, at_ = -1;
    bool resident_ = true;
    size_t vram_ = 0, host_b_ = 0;
    int max_n_ = 0, cells_ = 0, rb_ = 0;
    uint8_t* arena_ = nullptr;          // one device allocation: the small weights, the large ones or the two slots, the work buffers
    uint16_t* big_host_ = nullptr;      // streamed mode: the large matrices, pinned
    size_t block_n_ = 0, al1_off_ = 0, al2_off_ = 0, slot_n_ = 0;   // (16-bit values) a block's matrices; the aligner's in `big`
    // in the arena
    uint16_t *pe_w_ = nullptr, *pe_b_ = nullptr, *norm_ = nullptr, *al1_b_ = nullptr, *al2_b_ = nullptr;
    std::vector<uint16_t*> n1_, n2_, bqkv_, bo_;
    float* inv_freq_ = nullptr;
    uint16_t* big_dev_ = nullptr;       // resident mode: the large matrices
    uint16_t* slot_[2] = {nullptr, nullptr};   // streamed mode
    float *x_ = nullptr, *y_ = nullptr;
    uint16_t *xn_ = nullptr, *o_ = nullptr, *mid_ = nullptr;
    void* qkv_ = nullptr;               // q | k | v as fp16 [3][heads][patches][head dim]; the patches before the first block; the aligner's buffers after the last
    size_t qkv_bytes_ = 0;
    uint8_t* ws_ = nullptr;             // cuBLAS workspace
    std::vector<uint16_t> marks_;       // [3][out] host
    void* blas_ = nullptr;              // cublasHandle_t
    void *st_ = nullptr, *cs_ = nullptr;   // cudaStream_t: the work, the weight copies
    void *copied_[2] = {nullptr, nullptr}, *used_[2] = {nullptr, nullptr};   // cudaEvent_t per slot
};

}  // namespace dsv4vis
