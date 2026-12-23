// [dsv4-vision] DeepSeek-V4.1's vision tower (see dsv4_vision.cuh).
//
// One encode, N patches on a gh x gw grid:
//   patchify (the reference's (x / 255 - 0.5) / 0.5, BF16) -> x = patch_embed(patches)               FP32 [N][dim]
//   per block:
//     xn = norm1(x); q | k | v = wqkv(xn) + bias (rows in pieces of rb_: the FP32 GEMM output), q and k rotated,
//       all three as fp16 [heads][N][head dim]
//     o = attention(q, k, v) (k_vis_attn: fused, no score matrix); x += wo(o) + bias
//     xn = norm2(x); per row piece: x += w2(silu(gate) * up), gate | up = w1(xn)
//   xn = norm(x); the merge x merge unfold; GELU(w1 + b1); w2 + b2 -> BF16 rows
//
// Precision. x and every GEMM output are FP32. What a GEMM or the attention reads (xn, q / k / v, o, the MLP's
// product, the aligner's GELU) is fp16, written once from the FP32 value (vis_h), and the large weight matrices are
// turned from BF16 into fp16 on the card (exact: a BF16 value has 8 significant bits, a half 11). A BF16 model rounds
// each of these values to BF16 instead, and the tower is sensitive to that: with BF16 here single rows of a
// 1,024-token picture landed at a cosine of 0.78 against the unrounded tower (mean 0.9989), with fp16 at 0.996
// (mean 0.99998); src/dsv4/dsv4_vision_ref.h is that unrounded tower on the CPU and RefOpt::engine() this file's
// rounding. Keep the two in step.
//
// The row kernels (block_reduce, patchify, add_rows, rmsnorm, the rotary of qkv, silu_mul, unfold, bias_act), the
// GEMM helper and the streamed-weight path (two slots, a piece ahead of its use) are from Project Maya's vision tower
// (src/ds4/ds4_vision.cu, v1.2.22; reached here through upstream PR #159), used under its licence:
//
// MIT License
//
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "dsv4_vision.cuh"

#include "dsv4_vision_store.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>

namespace dsv4vis {
namespace {

#define VK(call)                                                                   \
    do {                                                                           \
        cudaError_t e_ = (call);                                                   \
        if (e_ != cudaSuccess) {                                                   \
            err = std::string("vision: ") + #call + ": " + cudaGetErrorString(e_); \
            return false;                                                          \
        }                                                                          \
    } while (0)
#define VB(call)                                                                                  \
    do {                                                                                          \
        cublasStatus_t e_ = (call);                                                               \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                        \
            err = std::string("vision: ") + #call + ": cuBLAS status " + std::to_string((int)e_); \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

constexpr int kT = 256;               // threads of the row kernels
constexpr size_t kWs = 32u << 20;     // cuBLAS workspace (in the arena: an encode allocates nothing)
constexpr int kRows = 1024;           // rows of a GEMM piece
constexpr int VTK = 32;               // attention: keys per tile
constexpr int VQW = 8;                // attention: warps per block, 16 queries each

// BF16 as bits (uint16_t), converted by hand: the same bits under C++17 and C++20
__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t bfr(float f) {   // round to nearest even
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// a value a GEMM or the attention reads next: fp16, saturated at the largest half (a NaN stays one)
__device__ __forceinline__ __half vis_h(float v) {
    return __float2half_rn(v > 65504.0f ? 65504.0f : v < -65504.0f ? -65504.0f : v);
}
__device__ __forceinline__ uint16_t vis_hb(float v) {   // ... as bits
    const __half h = vis_h(v);
    return *(const uint16_t*)&h;
}
// BF16 weights -> fp16 in place (exact but for a value below 2^-14, which keeps 2^-24 steps, or above 65504)
__global__ void k_vis_to_half(uint16_t* __restrict__ w, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = vis_hb(bf(w[i]));
}

__device__ float block_reduce(float v, bool is_max) {
    __shared__ float red[32];
    __shared__ float tot;
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, u) : v + u;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();   // (an earlier call's readers of red / tot are done)
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = lane < nw ? red[lane] : (is_max ? -FLT_MAX : 0.0f);
        for (int o = 16; o > 0; o >>= 1) {
            const float u = __shfl_xor_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, u) : v + u;
        }
        if (lane == 0) tot = v;
    }
    __syncthreads();
    return tot;
}

// patch i of the gh x gw grid: its 3 x p x p values, channel-major (the reference's reshape / permute): the model's
// BF16 input values, stored as fp16 (exact)
__global__ void k_vis_patchify(const uint8_t* __restrict__ rgb, int width, int gw, int p, uint16_t* __restrict__ out) {
    const int i = blockIdx.x, pp = p * p;
    for (int e = threadIdx.x; e < 3 * pp; e += blockDim.x) {
        const int c = e / pp, r = e % pp, y = (i / gw) * p + r / p, x = (i % gw) * p + r % p;
        const float u = (float)rgb[((size_t)y * width + x) * 3 + c];
        out[(size_t)i * 3 * pp + e] = vis_hb(bf(bfr(__fdiv_rn(__fsub_rn(__fdiv_rn(u, 255.0f), 0.5f), 0.5f))));
    }
}

// x[r] += y[r] (y null: nothing) + bias (null: nothing)
__global__ void k_vis_add_rows(float* __restrict__ x, const float* __restrict__ y, int ldy, const uint16_t* __restrict__ bias,
                               int dim) {
    const int r = blockIdx.x;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        float v = x[(size_t)r * dim + e];
        if (y != nullptr) v += y[(size_t)r * ldy + e];
        if (bias != nullptr) v += bf(bias[e]);
        x[(size_t)r * dim + e] = v;
    }
}

__global__ void k_vis_rmsnorm(const float* __restrict__ x, const uint16_t* __restrict__ w, int dim, float eps,
                              uint16_t* __restrict__ out) {
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * dim;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) ss += xr[e] * xr[e];
    ss = block_reduce(ss, false);
    const float rs = rsqrtf(ss / (float)dim + eps);
    for (int e = threadIdx.x; e < dim; e += blockDim.x) out[(size_t)r * dim + e] = vis_hb(bf(w[e]) * (xr[e] * rs));
}

// a piece's rows of wqkv's output (+ bias) into Q / K / V [heads][N][hd] (fp16), q and k rotated: a head's first half
// pairs with its second; frequency j < hd / 4 turns with the patch's row, the rest with its column
__global__ void k_vis_qkv(const float* __restrict__ y, const uint16_t* __restrict__ bias, int r0, int gw,
                          const float* __restrict__ inv_freq, int heads, int hd, int N, __half* __restrict__ Q,
                          __half* __restrict__ K, __half* __restrict__ V) {
    const int r = blockIdx.x, gr = r0 + r, dim = heads * hd, half = hd / 2, nf = hd / 4;
    const int row = gr / gw, col = gr % gw;
    const float* yr = y + (size_t)r * 3 * dim;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int which = i / (heads * half), j = i % (heads * half), head = j / half, d = j % half;
        const int base = which * dim + head * hd;
        const float x1 = yr[base + d] + bf(bias[base + d]);
        const float x2 = yr[base + d + half] + bf(bias[base + d + half]);
        float sn, cs;
        sincosf((float)(d < nf ? row : col) * inv_freq[d % nf], &sn, &cs);
        __half* o = (which ? K : Q) + ((size_t)head * N + gr) * hd;
        o[d] = vis_h(x1 * cs - x2 * sn);
        o[d + half] = vis_h(x2 * cs + x1 * sn);
    }
    for (int e = threadIdx.x; e < dim; e += blockDim.x)
        V[((size_t)(e / hd) * N + gr) * hd + e % hd] = vis_h(yr[2 * dim + e] + bf(bias[2 * dim + e]));
}

// fp16 mma.sync m16n8k16, FP32 accumulate (the instruction of the engine's prefill attention, dsv4_kernels.cuh)
__device__ __forceinline__ void vis_mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t vis_pack(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h;
}

// The fused attention of one head (blockIdx.y) and VQW tiles of 16 queries (one tile per warp): O = softmax(Q K^T
// scale) V over all N keys, bidirectional, without the N x N scores. Per tile of VTK keys (staged once per block in
// shared memory, fp16):
//   S = Q K^T on the tensor cores (the warp's Q fragments stay in registers for the whole walk);
//   the running softmax per query row: m = max(m, row max), O and l scaled by exp(m_old - m), P = exp(S - m);
//   O += P V on the tensor cores: the warp's S accumulators are already laid out as the P operand (an m16n8 result
//   holds, per thread, the two rows and two columns an m16k16 operand wants), so P never leaves the registers.
// The row statistics need the 4 threads that share a row: two shuffles, nothing shared between warps.
// Fragment layout (lane -> r = lane >> 2, c2 = 2 (lane & 3)): A (16 x 16): a0 = (row r, k c2 | c2 + 1), a1 = (row r + 8,
// the same k), a2 / a3 = the same rows at k + 8; B (16 x 8): b0 = (k c2 | c2 + 1, n r), b1 = k + 8; C (16 x 8): c0 | c1
// = (row r, n c2 | c2 + 1), c2 | c3 = row r + 8.
// O: fp16 bits [N][heads * HDV] (the wo GEMM's input). HDV: the head size (a multiple of 16).
template <int HDV>
__global__ void __launch_bounds__(VQW * 32) k_vis_attn(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                       const __half* __restrict__ V, int N, int heads, float scale,
                                                       uint16_t* __restrict__ O) {
    __shared__ __align__(16) __half Ks[VTK * HDV];
    __shared__ __align__(16) __half Vs[VTK * HDV];
    const int head = blockIdx.y, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int r = lane >> 2, c2 = (lane & 3) * 2;
    const int q0 = (blockIdx.x * VQW + w) * 16;   // this warp's queries q0 .. q0 + 15
    const bool live = q0 < N;                     // (a warp past the last query still stages keys and meets the barriers)
    const __half* Qh = Q + (size_t)head * N * HDV;
    const __half* Kh = K + (size_t)head * N * HDV;
    const __half* Vh = V + (size_t)head * N * HDV;
    uint32_t qa[HDV / 16][4];
#pragma unroll
    for (int ks = 0; ks < HDV / 16; ks++) {
        const int kc = ks * 16 + c2;
        const bool r0 = q0 + r < N, r1 = q0 + r + 8 < N;
        qa[ks][0] = r0 ? *(const uint32_t*)(Qh + (size_t)(q0 + r) * HDV + kc) : 0u;
        qa[ks][1] = r1 ? *(const uint32_t*)(Qh + (size_t)(q0 + r + 8) * HDV + kc) : 0u;
        qa[ks][2] = r0 ? *(const uint32_t*)(Qh + (size_t)(q0 + r) * HDV + kc + 8) : 0u;
        qa[ks][3] = r1 ? *(const uint32_t*)(Qh + (size_t)(q0 + r + 8) * HDV + kc + 8) : 0u;
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float acc[HDV / 8][4];
#pragma unroll
    for (int nt = 0; nt < HDV / 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    const int ntile = (N + VTK - 1) / VTK;
    for (int tile = 0; tile < ntile; tile++) {
        __syncthreads();   // the previous tile's readers are done
        for (int i = t; i < VTK * HDV / 2; i += VQW * 32) {   // keys and values of this tile, two fp16 per word
            const int key = tile * VTK + i / (HDV / 2), off = (i % (HDV / 2)) * 2;
            uint32_t kv = 0u, vv = 0u;
            if (key < N) {
                kv = *(const uint32_t*)(Kh + (size_t)key * HDV + off);
                vv = *(const uint32_t*)(Vh + (size_t)key * HDV + off);
            }
            ((uint32_t*)Ks)[i] = kv;
            ((uint32_t*)Vs)[i] = vv;
        }
        __syncthreads();
        if (!live) continue;
        // S = Q K^T: n tile nt = keys 8 nt .. 8 nt + 7 of the tile
        float sc[VTK / 8][4];
#pragma unroll
        for (int nt = 0; nt < VTK / 8; nt++) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < HDV / 16; ks++) {
            const int kc = ks * 16 + c2;
#pragma unroll
            for (int nt = 0; nt < VTK / 8; nt++) {
                const int key = 8 * nt + r;
                uint32_t b[2];
                b[0] = *(const uint32_t*)(Ks + key * HDV + kc);
                b[1] = *(const uint32_t*)(Ks + key * HDV + kc + 8);
                vis_mma(sc[nt], qa[ks], b);
            }
        }
        // scale, the keys past N out, the row maxima
        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < VTK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = tile * VTK + 8 * nt + c2 + (e & 1);
                const float v = key < N ? sc[nt][e] * scale : -INFINITY;
                sc[nt][e] = v;
                rmax[e >> 1] = fmaxf(rmax[e >> 1], v);
            }
        float al[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 1));
            rmax[h] = fmaxf(rmax[h], __shfl_xor_sync(0xffffffffu, rmax[h], 2));
            const float mn = fmaxf(m[h], rmax[h]);   // (finite: every tile holds at least one key)
            al[h] = expf(m[h] - mn);                 // (the first tile: exp(-inf) = 0 on an empty row)
            m[h] = mn;
        }
        float rs[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < VTK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float p = expf(sc[nt][e] - m[e >> 1]);   // (a key past N: exp(-inf) = 0)
                sc[nt][e] = p;
                rs[e >> 1] += p;
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 1);
            rs[h] += __shfl_xor_sync(0xffffffffu, rs[h], 2);
            l[h] = l[h] * al[h] + rs[h];
        }
        // O = alpha O + P V
#pragma unroll
        for (int nt = 0; nt < HDV / 8; nt++) {
            acc[nt][0] *= al[0];
            acc[nt][1] *= al[0];
            acc[nt][2] *= al[1];
            acc[nt][3] *= al[1];
        }
#pragma unroll
        for (int ks = 0; ks < VTK / 16; ks++) {
            uint32_t a[4];
            a[0] = vis_pack(sc[2 * ks][0], sc[2 * ks][1]);
            a[1] = vis_pack(sc[2 * ks][2], sc[2 * ks][3]);
            a[2] = vis_pack(sc[2 * ks + 1][0], sc[2 * ks + 1][1]);
            a[3] = vis_pack(sc[2 * ks + 1][2], sc[2 * ks + 1][3]);
            const int kk = ks * 16 + c2;   // keys kk, kk + 1 and kk + 8, kk + 9 of the tile
#pragma unroll
            for (int nt = 0; nt < HDV / 8; nt++) {
                const int d = 8 * nt + r;
                const __half2 b0 = __halves2half2(Vs[kk * HDV + d], Vs[(kk + 1) * HDV + d]);
                const __half2 b1 = __halves2half2(Vs[(kk + 8) * HDV + d], Vs[(kk + 9) * HDV + d]);
                uint32_t b[2] = {*(const uint32_t*)&b0, *(const uint32_t*)&b1};
                vis_mma(acc[nt], a, b);
            }
        }
    }
    if (!live) return;
    const int dim = heads * HDV;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int row = q0 + r + 8 * h;
        if (row >= N) continue;
        const float inv = 1.0f / l[h];
        uint16_t* op = O + (size_t)row * dim + head * HDV + c2;
#pragma unroll
        for (int nt = 0; nt < HDV / 8; nt++) {
            op[8 * nt] = vis_hb(acc[nt][2 * h] * inv);
            op[8 * nt + 1] = vis_hb(acc[nt][2 * h + 1] * inv);
        }
    }
}

// mid = silu(gate) * up, gate | up the halves of w1's row (FP32; the product as fp16)
__global__ void k_vis_silu_mul(const float* __restrict__ y, int inter, uint16_t* __restrict__ mid) {
    const int r = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= inter) return;
    const float gt = y[(size_t)r * 2 * inter + e], up = y[(size_t)r * 2 * inter + inter + e];
    mid[(size_t)r * inter + e] = vis_hb(gt / (1.0f + expf(-gt)) * up);
}

// the aligner's input: block (bi, bj) of the m x m patches as one row, value c * m * m + kh * m + kw (F.unfold's
// order), zero past the grid
__global__ void k_vis_unfold(const uint16_t* __restrict__ xn, int gh, int gw, int m, int dim, int lw,
                             uint16_t* __restrict__ un) {
    const int l = blockIdx.x, bi = l / lw, bj = l % lw, mm = m * m;
    for (int f = threadIdx.x; f < dim * mm; f += blockDim.x) {
        const int c = f / mm, k = f % mm, y = bi * m + k / m, x = bj * m + k % m;
        un[(size_t)l * dim * mm + f] = y < gh && x < gw ? xn[((size_t)y * gw + x) * dim + c] : (uint16_t)0;
    }
}

// gelu: out = GELU(y + bias) (erf) as fp16, the aligner's inner step; else out = y + bias as BF16, the rows the LLM takes
__global__ void k_vis_bias_act(const float* __restrict__ y, const uint16_t* __restrict__ bias, int n, int gelu,
                               uint16_t* __restrict__ out) {
    const int r = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const float v = y[(size_t)r * n + e] + bf(bias[e]);
    out[(size_t)r * n + e] = gelu ? vis_hb(0.5f * v * (1.0f + erff(v * 0.70710678118654752f))) : bfr(v);
}

int cdiv(int a, int b) { return (a + b - 1) / b; }

// y[r][o] = sum_k x[r][k] W[o][k] (row-major W [out][in] with row stride ldw, x [rows][ldx], both fp16; y [rows][ldy] FP32)
bool gemm(cublasHandle_t h, const uint16_t* W, int ldw, const uint16_t* x, int ldx, float* y, int ldy, int rows, int in,
          int out, std::string& err) {
    const float alpha = 1.0f, beta = 0.0f;
    VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, W, CUDA_R_16F, ldw, x, CUDA_R_16F, ldx, &beta, y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return true;
}

bool attn(int hd, const __half* Q, const __half* K, const __half* V, int N, int heads, uint16_t* O, cudaStream_t s) {
    const float scale = 1.0f / std::sqrt((float)hd);
    const dim3 grid(cdiv(N, 16 * VQW), heads);
    switch (hd) {
        case 32: k_vis_attn<32><<<grid, VQW * 32, 0, s>>>(Q, K, V, N, heads, scale, O); return true;
        case 64: k_vis_attn<64><<<grid, VQW * 32, 0, s>>>(Q, K, V, N, heads, scale, O); return true;
        case 128: k_vis_attn<128><<<grid, VQW * 32, 0, s>>>(Q, K, V, N, heads, scale, O); return true;
        default: return false;
    }
}

size_t up256(size_t b) { return (b + 255) / 256 * 256; }

}  // namespace

// where everything sits in the arena (byte offsets, 256-aligned) and the sizes behind them: one function for
// device_bytes() and load()
struct Tower::Lay {
    size_t pe_w = 0, pe_b = 0, norm = 0, al1_b = 0, al2_b = 0, inv_freq = 0;
    std::vector<size_t> n1, n2, bqkv, bo;
    size_t big = 0, slot0 = 0, slot1 = 0;
    size_t x = 0, xn = 0, qkv = 0, y = 0, o = 0, mid = 0, ws = 0, total = 0;
    size_t qkv_bytes = 0, block_n = 0, al1_off = 0, al2_off = 0, big_n = 0, slot_n = 0;
    int cells = 0, max_n = 0, rb = 0;

    Lay(const Geo& g, bool resident) {
        const size_t D = g.dim, I = g.inter, P = g.patch, M = g.merge, O = g.out;
        size_t off = 0;
        auto put = [&](size_t bytes) {
            const size_t o = off;
            off += up256(bytes);
            return o;
        };
        pe_w = put(D * 3 * P * P * 2);
        pe_b = put(D * 2);
        norm = put(D * 2);
        al1_b = put(O * 2);
        al2_b = put(O * 2);
        for (int l = 0; l < g.layers; l++) {
            n1.push_back(put(D * 2));
            n2.push_back(put(D * 2));
            bqkv.push_back(put(3 * D * 2));
            bo.push_back(put(D * 2));
        }
        const int hd = g.dim / g.heads;
        inv_freq = put((size_t)(hd / 4) * 4);
        // the large matrices: every block's [wqkv, wo, w1, w2], then the aligner's w1, w2
        block_n = 3 * D * D + D * D + 2 * I * D + D * I;
        al1_off = block_n * (size_t)g.layers;
        al2_off = al1_off + O * D * M * M;
        big_n = al2_off + O * O;
        slot_n = std::max(block_n, (size_t)1 << 22);
        if (resident) big = put(big_n * 2);
        else {
            slot0 = put(slot_n * 2);
            slot1 = put(slot_n * 2);
        }
        // the work buffers of the largest picture
        cells = max_cells(g);
        max_n = max_patches(g);
        rb = kRows;
        const size_t N = (size_t)max_n, L = (size_t)cells;
        qkv_bytes = std::max({3 * N * D * 2, N * 3 * P * P * 2, (L * D * M * M + 2 * L * O) * 2});
        x = put(N * D * 4);
        xn = put(N * D * 2);
        qkv = put(qkv_bytes);
        y = put(std::max((size_t)rb * std::max({3 * D, 2 * I, D}), L * O) * 4);
        o = put(std::max(N * D * 2, N * 3 * P * P));
        mid = put((size_t)rb * I * 2);
        ws = put(kWs);
        total = off;
    }
};

Tower::~Tower() { release(); }

size_t Tower::device_bytes(const Geo& g, bool resident) { return covers(g).empty() ? Lay(g, resident).total : 0; }

std::string Tower::covers(const Geo& g) {
    const int hd = g.heads > 0 ? g.dim / g.heads : 0;
    if (g.layers <= 0 || g.dim <= 0 || hd * g.heads != g.dim || g.patch <= 0 || g.merge <= 0 || g.inter <= 0 || g.out <= 0 ||
        g.max_tokens < 5)
        return "vision: geometry not covered";
    if (hd != 32 && hd != 64 && hd != 128)
        return "vision: attention heads of " + std::to_string(hd) + " are not covered (32, 64 or 128)";
    return "";
}

void Tower::release() {
    if (at_ < 0) return;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(at_);
    if (st_) cudaStreamSynchronize((cudaStream_t)st_);
    if (cs_) cudaStreamSynchronize((cudaStream_t)cs_);
    for (int i = 0; i < 2; i++) {
        if (copied_[i]) cudaEventDestroy((cudaEvent_t)copied_[i]);
        if (used_[i]) cudaEventDestroy((cudaEvent_t)used_[i]);
        copied_[i] = used_[i] = nullptr;
    }
    if (blas_) cublasDestroy((cublasHandle_t)blas_);
    if (st_) cudaStreamDestroy((cudaStream_t)st_);
    if (cs_) cudaStreamDestroy((cudaStream_t)cs_);
    if (arena_) cudaFree(arena_);
    if (big_host_) cudaFreeHost(big_host_);
    cudaSetDevice(cur);
    blas_ = st_ = cs_ = nullptr;
    arena_ = nullptr;
    big_host_ = nullptr;
    dev_ = at_ = -1;
    vram_ = host_b_ = 0;
}

const uint16_t* Tower::marker(int kind) const {
    if (marks_.empty()) return nullptr;
    const int i = kind == ROW_START ? 0 : kind == ROW_NEWLINE ? 1 : kind == ROW_END ? 2 : -1;
    return i < 0 ? nullptr : marks_.data() + (size_t)i * g_.out;
}

bool Tower::load(const VisionStore& st, int device, bool resident, std::string& err) {
    release();
    g_ = st.geo();
    err = covers(g_);
    if (!err.empty()) return false;
    resident_ = resident;
    const Lay lay(g_, resident);
    const int D = g_.dim, I = g_.inter, P = g_.patch, M = g_.merge, hd = D / g_.heads;
    max_n_ = lay.max_n, cells_ = lay.cells, rb_ = lay.rb;
    block_n_ = lay.block_n, al1_off_ = lay.al1_off, al2_off_ = lay.al2_off, slot_n_ = lay.slot_n;
    qkv_bytes_ = lay.qkv_bytes;
    int cur = 0;
    cudaGetDevice(&cur);
    VK(cudaSetDevice(device));
    at_ = device;
    auto fail = [&]() {   // (err is set) everything taken so far goes back
        release();
        cudaGetLastError();
        cudaSetDevice(cur);
        return false;
    };
    if (cudaMalloc((void**)&arena_, lay.total) != cudaSuccess) {
        arena_ = nullptr;
        err = "vision: no device memory for the tower (" + std::to_string(lay.total >> 20) + " MiB on CUDA" +
              std::to_string(device) + ")";
        return fail();
    }
    vram_ = lay.total;
    auto at = [&](size_t o) { return arena_ + o; };
    pe_w_ = (uint16_t*)at(lay.pe_w), pe_b_ = (uint16_t*)at(lay.pe_b), norm_ = (uint16_t*)at(lay.norm);
    al1_b_ = (uint16_t*)at(lay.al1_b), al2_b_ = (uint16_t*)at(lay.al2_b);
    n1_.assign(g_.layers, nullptr), n2_.assign(g_.layers, nullptr), bqkv_.assign(g_.layers, nullptr), bo_.assign(g_.layers, nullptr);
    for (int l = 0; l < g_.layers; l++) {
        n1_[l] = (uint16_t*)at(lay.n1[l]), n2_[l] = (uint16_t*)at(lay.n2[l]);
        bqkv_[l] = (uint16_t*)at(lay.bqkv[l]), bo_[l] = (uint16_t*)at(lay.bo[l]);
    }
    inv_freq_ = (float*)at(lay.inv_freq);
    big_dev_ = resident ? (uint16_t*)at(lay.big) : nullptr;
    slot_[0] = resident ? nullptr : (uint16_t*)at(lay.slot0);
    slot_[1] = resident ? nullptr : (uint16_t*)at(lay.slot1);
    x_ = (float*)at(lay.x), xn_ = (uint16_t*)at(lay.xn), qkv_ = at(lay.qkv), y_ = (float*)at(lay.y);
    o_ = (uint16_t*)at(lay.o), mid_ = (uint16_t*)at(lay.mid), ws_ = at(lay.ws);
    // the small weights (resident in both modes)
    auto small = [&](const std::string& name, std::initializer_list<int64_t> shape, uint16_t* dst, size_t n) -> bool {
        const uint16_t* src = st.get(name, shape, err);
        if (src == nullptr) return false;
        VK(cudaMemcpy(dst, src, n * 2, cudaMemcpyHostToDevice));
        return true;
    };
    bool ok = small("vision.patch_embed.proj.weight", {D, 3 * P * P}, pe_w_, (size_t)D * 3 * P * P) &&
              small("vision.patch_embed.proj.bias", {D}, pe_b_, D) && small("vision.norm.weight", {D}, norm_, D) &&
              small("aligner.w1.bias", {g_.out}, al1_b_, g_.out) && small("aligner.w2.bias", {g_.out}, al2_b_, g_.out);
    for (int l = 0; l < g_.layers && ok; l++) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        ok = small(B + "norm1.weight", {D}, n1_[l], D) && small(B + "norm2.weight", {D}, n2_[l], D) &&
             small(B + "attn.wqkv.bias", {3 * D}, bqkv_[l], (size_t)3 * D) && small(B + "attn.wo.bias", {D}, bo_[l], D);
    }
    if (!ok) return fail();
    {   // the rotary's frequencies: theta ^ -(2i / (hd / 2)), hd / 4 of them
        const int nf = hd / 4;
        std::vector<float> f(nf);
        for (int i = 0; i < nf; i++) f[i] = 1.0f / std::pow(g_.theta, (float)(2 * i) / (float)(hd / 2));
        if (cudaMemcpy(inv_freq_, f.data(), (size_t)nf * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "vision: copying the rotary frequencies failed";
            return fail();
        }
    }
    // the large matrices: onto the card (resident) or into pinned host memory (streamed)
    if (!resident) {
        if (cudaHostAlloc((void**)&big_host_, lay.big_n * 2, cudaHostAllocDefault) != cudaSuccess) {
            big_host_ = nullptr;
            err = "vision: pinning " + std::to_string((lay.big_n * 2) >> 20) + " MiB of host memory failed";
            return fail();
        }
        host_b_ = lay.big_n * 2;
    }
    auto large = [&](const std::string& name, std::initializer_list<int64_t> shape, size_t off, size_t n) -> bool {
        const uint16_t* src = st.get(name, shape, err);
        if (src == nullptr) return false;
        if (resident) VK(cudaMemcpy(big_dev_ + off, src, n * 2, cudaMemcpyHostToDevice));
        else memcpy(big_host_ + off, src, n * 2);
        return true;
    };
    for (int l = 0; l < g_.layers && ok; l++) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        const size_t b = (size_t)l * block_n_;
        ok = large(B + "attn.wqkv.weight", {3 * D, D}, b, (size_t)3 * D * D) &&
             large(B + "attn.wo.weight", {D, D}, b + (size_t)3 * D * D, (size_t)D * D) &&
             large(B + "mlp.w1.weight", {2 * I, D}, b + (size_t)4 * D * D, (size_t)2 * I * D) &&
             large(B + "mlp.w2.weight", {D, I}, b + (size_t)4 * D * D + (size_t)2 * I * D, (size_t)D * I);
    }
    ok = ok && large("aligner.w1.weight", {g_.out, (int64_t)D * M * M}, al1_off_, (size_t)g_.out * D * M * M) &&
         large("aligner.w2.weight", {g_.out, g_.out}, al2_off_, (size_t)g_.out * g_.out);
    if (!ok) return fail();
    // the GEMMs take fp16: the patch embedding's weights and the resident large matrices are converted once, here;
    // streamed pieces after each upload (fetch)
    {
        const size_t npe = (size_t)D * 3 * P * P;
        k_vis_to_half<<<(unsigned)((npe + kT - 1) / kT), kT>>>(pe_w_, npe);
        if (resident) k_vis_to_half<<<(unsigned)((lay.big_n + kT - 1) / kT), kT>>>(big_dev_, lay.big_n);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            err = "vision: converting the weights to fp16 failed";
            return fail();
        }
    }
    marks_.assign((size_t)3 * g_.out, 0);
    const char* mk[3] = {"image_start", "image_newline", "image_end"};
    for (int i = 0; i < 3; i++) {
        const uint16_t* src = st.get(mk[i], {g_.out}, err);
        if (src == nullptr) return fail();
        memcpy(marks_.data() + (size_t)i * g_.out, src, (size_t)g_.out * 2);
    }
    // the cuBLAS handle and the two streams; the workspace is the arena's (set after the stream: setting a stream
    // puts the handle back on its own pool)
    {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "vision: cublasCreate failed";
            return fail();
        }
        blas_ = h;
        for (void** p : {&st_, &cs_}) {
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
                err = "vision: creating a stream failed";
                return fail();
            }
            *p = s;
        }
        if (cublasSetStream(h, (cudaStream_t)st_) != CUBLAS_STATUS_SUCCESS ||
            cublasSetWorkspace(h, ws_, kWs) != CUBLAS_STATUS_SUCCESS) {
            err = "vision: cuBLAS stream / workspace setup failed";
            return fail();
        }
    }
    for (int i = 0; i < 2; i++) {
        cudaEvent_t a = nullptr, b = nullptr;
        if (cudaEventCreateWithFlags(&a, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&b, cudaEventDisableTiming) != cudaSuccess) {
            err = "vision: creating an event failed";
            return fail();
        }
        copied_[i] = a;
        used_[i] = b;
    }
    dev_ = device;
    {   // one small picture through the whole tower: every kernel and cuBLAS path is loaded before the engine plans the
        // card's memory, and a tower that computes nothing is found here, not at the first request
        int side = P * std::min(2 * M, 6), nh = 0, nw = 0;
        if (!grid_of(g_, side, side, &nh, &nw).empty()) side = P;
        std::vector<uint8_t> px((size_t)side * side * 3);
        for (size_t i = 0; i < px.size(); i++) px[i] = (uint8_t)(37 + i * 29 % 181);
        std::vector<uint16_t> rows;
        if (!encode(px.data(), side, side, rows, nh, nw, err)) return fail();
        bool finite = !rows.empty(), varies = false;
        for (uint16_t b : rows) {
            finite = finite && (b & 0x7f80) != 0x7f80;
            varies = varies || b != rows[0];
        }
        if (!finite || !varies) {
            err = std::string("vision: the tower's self-test picture came out ") + (finite ? "constant" : "not finite") +
                  " (a broken container?)";
            return fail();
        }
        encodes = 0;
        last_ms = 0;
        total_ms = 0;
    }
    cudaSetDevice(cur);
    return true;
}

bool Tower::encode(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w,
                   std::string& err, double* ms) {
    if (dev_ < 0) {
        err = "vision: not loaded";
        return false;
    }
    if (rgb == nullptr) {
        err = "vision: no pixels";
        return false;
    }
    err = grid_of(g_, width, height, &n_h, &n_w);
    if (!err.empty()) {
        err = "vision: " + err;
        return false;
    }
    std::lock_guard<std::mutex> one(mu_);   // (the time below is the encode's own, without the wait for another one)
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(dev_);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run(rgb, width, height, rows, n_h, n_w, err);
    // every copy and kernel of this encode is done before it returns (one that failed half way too)
    cudaStreamSynchronize((cudaStream_t)st_);
    cudaStreamSynchronize((cudaStream_t)cs_);
    if (!ok) cudaGetLastError();
    cudaSetDevice(cur);
    const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_ms = took;
    if (ms) *ms = took;
    if (ok) {
        encodes++;
        total_ms = total_ms + took;
    }
    return ok;
}

bool Tower::run(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w,
                std::string& err) {
    const Geo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads, H3 = 3 * D;
    const int gh = height / P, gw = width / P, N = gh * gw, L = n_h * n_w;
    if (N > max_n_ || L > cells_) {
        err = "vision: a picture of " + std::to_string(width) + " x " + std::to_string(height) + " pixels is more than the tower's buffers hold";
        return false;
    }
    cublasHandle_t h = (cublasHandle_t)blas_;
    cudaStream_t s = (cudaStream_t)st_, cs = (cudaStream_t)cs_;
    // the weights in the order the encode takes them: the blocks, then the aligner's (streamed: in pieces of a slot)
    struct Piece {
        size_t off, n;
    };
    std::vector<Piece> pcs;
    for (int l = 0; l < g.layers; l++) pcs.push_back({(size_t)l * block_n_, block_n_});
    const int in1 = D * M * M;
    const int r1 = resident_ ? g.out : (int)std::min<size_t>(g.out, slot_n_ / in1);
    const int r2 = resident_ ? g.out : (int)std::min<size_t>(g.out, slot_n_ / g.out);
    if (r1 < 1 || r2 < 1) {
        err = "vision: an aligner row does not fit a weight slot";
        return false;
    }
    for (int o0 = 0; o0 < g.out; o0 += r1) pcs.push_back({al1_off_ + (size_t)o0 * in1, (size_t)std::min(r1, g.out - o0) * in1});
    for (int o0 = 0; o0 < g.out; o0 += r2)
        pcs.push_back({al2_off_ + (size_t)o0 * g.out, (size_t)std::min(r2, g.out - o0) * g.out});
    // streamed mode: piece i passes through slot i % 2; its copy starts once the slot's previous work has run, and the
    // work that reads it waits for the copy (the next piece's copy runs under this piece's work)
    auto fetch = [&](size_t i) -> bool {
        const int k = (int)(i % 2);
        VK(cudaStreamWaitEvent(cs, (cudaEvent_t)used_[k], 0));
        VK(cudaMemcpyAsync(slot_[k], big_host_ + pcs[i].off, pcs[i].n * 2, cudaMemcpyHostToDevice, cs));
        k_vis_to_half<<<(unsigned)((pcs[i].n + kT - 1) / kT), kT, 0, cs>>>(slot_[k], pcs[i].n);   // (the host copy stays BF16)
        VK(cudaEventRecord((cudaEvent_t)copied_[k], cs));
        return true;
    };
    size_t pi = 0;   // the piece being used
    auto take = [&]() -> const uint16_t* {
        if (resident_) return big_dev_ + pcs[pi].off;
        const int k = (int)(pi % 2);
        if (pi + 1 < pcs.size() && !fetch(pi + 1)) return nullptr;
        if (cudaStreamWaitEvent(s, (cudaEvent_t)copied_[k], 0) != cudaSuccess) {
            err = "vision: waiting for a weight copy failed";
            return nullptr;
        }
        return slot_[k];
    };
    auto done = [&]() {   // the piece's work is queued: its slot is free once that ran
        if (!resident_) cudaEventRecord((cudaEvent_t)used_[pi % 2], s);
        ++pi;
    };
    if (!resident_ && !fetch(0)) return false;

    // the patches (the pixels in o_, the patches in the q | k | v buffer: both free until the first block)
    uint8_t* d_rgb = (uint8_t*)o_;
    uint16_t* patch = (uint16_t*)qkv_;
    VK(cudaMemcpyAsync(d_rgb, rgb, (size_t)width * height * 3, cudaMemcpyHostToDevice, s));
    k_vis_patchify<<<N, kT, 0, s>>>(d_rgb, width, gw, P, patch);
    if (!gemm(h, pe_w_, 3 * P * P, patch, 3 * P * P, x_, D, N, 3 * P * P, D, err)) return false;
    k_vis_add_rows<<<N, kT, 0, s>>>(x_, nullptr, 0, pe_b_, D);

    __half* Q = (__half*)qkv_;
    __half* K = Q + (size_t)N * D;
    __half* V = K + (size_t)N * D;
    for (int l = 0; l < g.layers; l++) {
        const uint16_t* wqkv = take();
        if (wqkv == nullptr) return false;
        const uint16_t *wo = wqkv + (size_t)H3 * D, *w1 = wo + (size_t)D * D, *w2 = w1 + (size_t)2 * I * D;
        k_vis_rmsnorm<<<N, kT, 0, s>>>(x_, n1_[l], D, g.eps, xn_);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, wqkv, D, xn_ + (size_t)r0 * D, D, y_, H3, nr, D, H3, err)) return false;
            k_vis_qkv<<<nr, kT, 0, s>>>(y_, bqkv_[l], r0, gw, inv_freq_, g.heads, hd, N, Q, K, V);
        }
        if (!attn(hd, Q, K, V, N, g.heads, o_, s)) {
            err = "vision: attention heads of " + std::to_string(hd) + " are not covered";
            return false;
        }
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, wo, D, o_ + (size_t)r0 * D, D, y_, D, nr, D, D, err)) return false;
            k_vis_add_rows<<<nr, kT, 0, s>>>(x_ + (size_t)r0 * D, y_, D, bo_[l], D);
        }
        k_vis_rmsnorm<<<N, kT, 0, s>>>(x_, n2_[l], D, g.eps, xn_);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, w1, D, xn_ + (size_t)r0 * D, D, y_, 2 * I, nr, D, 2 * I, err)) return false;
            k_vis_silu_mul<<<dim3(cdiv(I, kT), nr), kT, 0, s>>>(y_, I, mid_);
            if (!gemm(h, w2, I, mid_, I, y_, D, nr, I, D, err)) return false;
            k_vis_add_rows<<<nr, kT, 0, s>>>(x_ + (size_t)r0 * D, y_, D, nullptr, D);
        }
        done();
        // One block's work is on the card at a time. An encode may run beside the engine (the server encodes ahead on
        // a worker thread), and the engine synchronizes the whole device when it switches sequences or borrows prefill
        // workspace: such a sync then waits for one block (milliseconds), not for the rest of the picture
        VK(cudaStreamSynchronize(s));
    }
    k_vis_rmsnorm<<<N, kT, 0, s>>>(x_, norm_, D, g.eps, xn_);

    // the aligner (its buffers in the q | k | v buffer, free after the last block)
    uint16_t* un = (uint16_t*)qkv_;
    uint16_t* a16 = un + (size_t)L * in1;
    uint16_t* outb = a16 + (size_t)L * g.out;
    k_vis_unfold<<<L, kT, 0, s>>>(xn_, gh, gw, M, D, n_w, un);
    for (int o0 = 0; o0 < g.out; o0 += r1) {
        const uint16_t* w = take();
        if (w == nullptr) return false;
        if (!gemm(h, w, in1, un, in1, y_ + o0, g.out, L, in1, std::min(r1, g.out - o0), err)) return false;
        done();
    }
    k_vis_bias_act<<<dim3(cdiv(g.out, kT), L), kT, 0, s>>>(y_, al1_b_, g.out, 1, a16);
    for (int o0 = 0; o0 < g.out; o0 += r2) {
        const uint16_t* w = take();
        if (w == nullptr) return false;
        if (!gemm(h, w, g.out, a16, g.out, y_ + o0, g.out, L, g.out, std::min(r2, g.out - o0), err)) return false;
        done();
    }
    k_vis_bias_act<<<dim3(cdiv(g.out, kT), L), kT, 0, s>>>(y_, al2_b_, g.out, 0, outb);
    rows.resize((size_t)L * g.out);
    VK(cudaMemcpyAsync(rows.data(), outb, rows.size() * 2, cudaMemcpyDeviceToHost, s));
    VK(cudaStreamSynchronize(s));
    VK(cudaGetLastError());
    return true;
}

}  // namespace dsv4vis
