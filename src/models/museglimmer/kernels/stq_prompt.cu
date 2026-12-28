// src/models/museglimmer/kernels/stq_prompt.cu - dense STQ-Trellis (PAIR1) prompt path for Muse Glimmer (M = 1..kChunk):
//   - Default prompt mode Mxfp8All: block-scaled MXFP8 (mxf8f6f4) for both Attention and MLP;
//     Hybrid (FP16 Attention + MXFP8 MLP) and Fp16 (FP16->FP32 reference) are retained for parity tests.
//   - Fused FP32 RMS norm + gate/up Hadamard-128 + FP16 block scaling (Fp16 path).
//   - Row-invariant across M, chunk splits, and multi-GPU splits with zero persistent weight dequantization buffer.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// cuBLAS INT8 path used by the dense STQ prompt MLP/projections: the converted int8 strip [rows x K] times the
// row-major int8 activations [M x K] is exactly C(col-major rows x M) = W^T * X, and C's storage equals a
// row-major [M x rows] raw-int32 matrix. Per-row weight scale and per-token activation scale are fused into the
// consumer kernels (SwiGLU / output Hadamard) so no extra quantized-output pass is needed.
cublasHandle_t i8_cublas_handle() {
    static cublasHandle_t h = [] {
        const char* e = std::getenv("BASALT_I8_CUBLAS");
        if (e && e[0] == '0') return (cublasHandle_t) nullptr;
        cublasHandle_t x = nullptr;
        if (cublasCreate(&x) != CUBLAS_STATUS_SUCCESS) return (cublasHandle_t) nullptr;
        cublasSetMathMode(x, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(x, CUBLAS_POINTER_MODE_HOST);
        return x;
    }();
    return h;
}

struct I8LtState {
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    bool enabled = false;
    struct Plan {
        cublasLtMatmulAlgo_t algo{};
        size_t ws = 0;
        bool ok = false;
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t ad = nullptr, bd = nullptr, cd = nullptr;
    };
    std::unordered_map<uint64_t, Plan> plans;
    std::mutex mu;
};
I8LtState& i8_lt_state() {
    static I8LtState* s = [] {
        I8LtState* q = new I8LtState();
        const char* e = std::getenv("BASALT_I8_LT");
        if (e && e[0] == '0') return q;
        if (cublasLtCreate(&q->h) != CUBLAS_STATUS_SUCCESS) { q->h = nullptr; return q; }
        // Small persistent workspace: enough for the tensor-core int8 kernels; never fail the engine if tight.
        const size_t candidates[] = {32u << 20, 16u << 20, 8u << 20, 4u << 20, 0};
        for (size_t b : candidates) {
            if (b == 0) { q->ws = nullptr; q->ws_bytes = 0; break; }
            if (cudaMalloc(&q->ws, b) == cudaSuccess) { q->ws_bytes = b; break; }
            cudaGetLastError();
        }
        q->enabled = true;
        return q;
    }();
    return *s;
}

bool i8_lt_gemm(const int8_t* w, int rows, int K, const int8_t* act, int M, int32_t* out, cudaStream_t st) {
    I8LtState& s = i8_lt_state();
    if (!s.h) return false;
    const uint64_t key = ((uint64_t) (uint32_t) rows << 40) ^ ((uint64_t) (uint32_t) K << 16) ^ (uint64_t) (uint32_t) M;
    I8LtState::Plan* pp = nullptr;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.plans.find(key);
        if (it == s.plans.end()) {
            I8LtState::Plan p;
            cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
            bool made = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&p.ad, CUDA_R_8I, K, rows, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&p.bd, CUDA_R_8I, K, M, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&p.cd, CUDA_R_32I, rows, M, rows) == CUBLAS_STATUS_SUCCESS;
            if (made) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &s.ws_bytes,
                                                        sizeof(s.ws_bytes)) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulHeuristicResult_t r{};
                    int got = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(s.h, p.op, p.ad, p.bd, p.cd, p.cd, pref, 1, &r, &got) ==
                            CUBLAS_STATUS_SUCCESS &&
                        got > 0) {
                        p.algo = r.algo;
                        p.ws = std::min(r.workspaceSize, s.ws_bytes);
                        p.ok = r.state == CUBLAS_STATUS_SUCCESS;
                    }
                }
                if (pref) cublasLtMatmulPreferenceDestroy(pref);
            }
            it = s.plans.emplace(key, p).first;
        }
        pp = &it->second;
    }
    if (!pp->ok) return false;
    int32_t alpha = 1, beta = 0;
    cublasLtMatmulAlgo_t algo = pp->algo;
    return cublasLtMatmul(s.h, pp->op, &alpha, w, pp->ad, act, pp->bd, &beta, out, pp->cd, out, pp->cd, &algo,
                          pp->ws ? (uint8_t*) s.ws : nullptr, pp->ws, st) == CUBLAS_STATUS_SUCCESS;
}

bool i8_cublas_gemm_raw(const int8_t* w, int rows, int K, const int8_t* act, int M, int32_t* out, cudaStream_t st) {
    cublasHandle_t h = i8_cublas_handle();
    if (!h || !w || !act || !out) return false;
    static const bool lt_on = [] {
        const char* e = std::getenv("BASALT_I8_LT");
        return e && e[0] == '1';
    }();
    if (lt_on && i8_lt_gemm(w, rows, K, act, M, out, st)) return true;
    cublasSetStream(h, st);
    int32_t alpha = 1, beta = 0;
    const cublasStatus_t s =
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, M, K, &alpha, w, CUDA_R_8I, K, act, CUDA_R_8I, K, &beta,
                     out, CUDA_R_32I, rows, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "[i8cublas] cublasGemmEx failed status=%d rows=%d K=%d M=%d; using custom kernel\n",
                    (int) s, rows, K, M);
        }
        return false;
    }
    return true;
}

#if BASALT_CUDA_CC >= 120
std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Mxfp8All)};
#else
std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Fp16)};
#endif

// ---- FP32 RMS norm (same 1024-thread reduction order as glue.cu's ffn_end) -------------------------------------------

constexpr int kNormThreads = 1024;
constexpr int kNormHeld = 8;

__device__ __forceinline__ float block_sum_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kNormThreads) stq_rms_norm_f32_kernel(const float* x, const float* w, float eps,
                                                                        int width, float* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x, n = (width - tid + kNormThreads - 1) / kNormThreads;
    const float* xr = x + (size_t) blockIdx.x * (size_t) width;
    float* yr = out + (size_t) blockIdx.x * (size_t) width;
    float xv[kNormHeld], wv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kNormThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kNormThreads] : 0.f;
        if (j < n) ss += xv[j] * xv[j];
    }
    const float inv = 1.0f / sqrtf(block_sum_1024(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j)
        if (j < n) yr[tid + j * kNormThreads] = xv[j] * inv * wv[j];
}

// ---- Stage 1: prompt input Hadamard-128 + per-128-block FP16 scaling (coalesced K-block-major inv) -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                             const uint16_t* suh1, __half* hi, float* inv, int K,
                                                             int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    split128_hi_t(v, smax, hi, inv, m, t, M, K, b, (unsigned) i128);
}

// Fused FP32 RMS norm + gate/up input Hadamard-128 + FP16 block scaling (Fp16 mode Stage-3 fusion).
__global__ void __launch_bounds__(kNormThreads) stq_prompt_norm_fp16_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    __half* hi, float* inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
                const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                hi[row * (size_t) K + (size_t) blk * kHad + frag_pos(i128)] = __float2half_rn(vh * s);
                if (i128 == 0) {
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] =
                        nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
                }
            }
            __syncthreads();
        }
    }
}

// FP8 (E4M3) variant of stq_prompt_in_kernel: Hadamard-128 then split128_hi8_t into plain k-major hi8.
__global__ void __launch_bounds__(kHad) stq_prompt_in_fp8_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                                 const uint16_t* suh1, uint8_t* hi8, float* inv,
                                                                 int K, int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    split128_hi8_t(v, smax, hi8, inv, m, t, M, K, b, (unsigned) i128);
}

// FP8 (E4M3) variant of stq_prompt_norm_fp16_in_kernel: fused RMS norm + Hadamard-128 + E4M3 block scaling.
__global__ void __launch_bounds__(kNormThreads) stq_prompt_norm_fp8_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1, uint8_t* hi8,
    float* inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
                const float s = nz ? __uint_as_float((uint32_t) (127 + 7 - ex) << 23) : 0.f;
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                hi8[row * (size_t) K + (size_t) blk * kHad + (size_t) i128] = float_to_fp8_e4m3(vh * s);
                if (i128 == 0) {
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] =
                        nz ? __uint_as_float((uint32_t) (127 + ex - 13) << 23) : 0.f;
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2: fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM (64 rows x 128 tokens/CTA) ---------
// ACC_F16 = false: FP16->FP32 exact block accum; ACC_F16 = true: 2x GeForce sm_120 rate FP16->FP16 per-128-K-block
// partial accum folded into FP32 outer accum (overflow-proof because split128_hi_t scales amax <= 64).

struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const uint8_t* hi8;  // same buffer as hi, reinterpreted for the FP8 path
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
};

constexpr int kPromptWarps = 8;

template<int N>
struct StaticPromptPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PromptGemmArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynPromptPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PromptGemmArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

template<class Policy, bool ACC_F16>
__device__ __forceinline__ void prompt_gemm_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                  uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;   // 0..1 (band-pair within the 64-row CTA tile)
    const int warp_m = warp & 3;    // 0..3 (32-token quarter within the 128-token CTA tile)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    // Preload stage-0 static weights via cp.async.cg before pdl_wait(); signal dependents only after the K-loop.
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            if constexpr (ACC_F16) {
                uint32_t dh0[4][2] = {};
                uint32_t dh1[4][2] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
                    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][0]));
                    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][1]));
                    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][0]));
                    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][1]));
                    rh0[g][0] = fmaf(p0a.x, s0, rh0[g][0]);
                    rh0[g][1] = fmaf(p0a.y, s1, rh0[g][1]);
                    rh0[g][2] = fmaf(p0b.x, s0, rh0[g][2]);
                    rh0[g][3] = fmaf(p0b.y, s1, rh0[g][3]);
                    rh1[g][0] = fmaf(p1a.x, s0, rh1[g][0]);
                    rh1[g][1] = fmaf(p1a.y, s1, rh1[g][1]);
                    rh1[g][2] = fmaf(p1b.x, s0, rh1[g][2]);
                    rh1[g][3] = fmaf(p1b.y, s1, rh1[g][3]);
                }
            } else {
                float dh0[4][4] = {};
                float dh1[4][4] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rh0[g][j] = fmaf(dh0[g][j], sc, rh0[g][j]);
                        rh1[g][j] = fmaf(dh1[g][j], sc, rh1[g][j]);
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}

template<class Policy, bool ACC_F16>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    prompt_gemm_stage<Policy, ACC_F16>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

// Pack one row of an FP8 m16n8k32 fragment (k = 4*tig .. 4*tig+3 within a k32 sub-block) from the FP16 fragments
// `af_lo` (k 0..15) and `af_hi` (k 16..31) of the same 16-row segment.  A half2 pair for k pair j lives in source lane
// tig' = j & 3, register: rows gid (af[0] low / af[2] high) and gid+8 (af[1] / af[3]).  Note the shuffle source
// register is evaluated in the SOURCE lane, so both the low-k and high-k register must be shuffled and selected here.
__device__ __forceinline__ uint32_t pack_fp8_row(const uint32_t (&af)[4], int lane, int tig, bool hi_row) {
    const int s0 = (lane & ~3) | ((2 * tig) & 3);
    const int s1 = (lane & ~3) | ((2 * tig + 1) & 3);
    const int reg_lo = hi_row ? 1 : 0;   // row gid / gid+8, k 0..7 of the k16 tile
    const int reg_hi = hi_row ? 3 : 2;   // row gid / gid+8, k 8..15 of the k16 tile
    const uint32_t l0 = __shfl_sync(0xffffffffu, af[reg_lo], s0);
    const uint32_t l1 = __shfl_sync(0xffffffffu, af[reg_lo], s1);
    const uint32_t u0 = __shfl_sync(0xffffffffu, af[reg_hi], s0);
    const uint32_t u1 = __shfl_sync(0xffffffffu, af[reg_hi], s1);
    const bool use_hi = tig >= 2;
    const uint32_t h0 = use_hi ? u0 : l0;
    const uint32_t h1 = use_hi ? u1 : l1;
    return (uint32_t) half2_to_fp8x2_scaled(h0) | ((uint32_t) half2_to_fp8x2_scaled(h1) << 16);
}

// FP8 twin of prompt_gemm_stage: one stage holds a full 128-K block of E4M3 activations (16 KiB) plus the
// same trellis words; A fragments are rebuilt per k32 sub-block from two k16 tiles (decode + shuffle + cvt),
// B fragments are plain k-major 4-byte chunks; FP32 accumulators fold once per 128-K block via inv (which
// already includes 1/W_SCALE).
template<class Policy>
__device__ __forceinline__ void prompt_gemm_stage_fp8(const PromptGemmArgs& a, unsigned bx, unsigned by,
                                                      unsigned tx, uint8_t (*bsmem8)[128][128],
                                                      uint32_t (*wsmem)[2][512]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;
    const int warp_m = warp & 3;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            // 128-K stage holds both 64-K halves: hidx even -> slots 0..3 (uint4 offset 0), odd -> 4..7 (offset n)
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + (size_t) (hidx & 1) * (size_t) n + w_idx,
                           src_w + w_idx);
        }
    };

    if (nb > 0) {
        issue_w(0, 0);
        issue_w(0, 1);
    }
    bk::pdl_wait();

    const uint8_t* hi8_m = a.hi8 + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const uint8_t* load_hi8_row = hi8_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b8 = [&](int stage, int blk) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi8_row + (size_t) blk * kHad);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem8[stage][load_tok_local] + load_half * 64 + q * 16);
            cp_async_cg_16(dst_b, src_b + load_half * 4 + q);
        }
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b8(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const bool has_next = (b + 1 < nb);
            if (has_next) {
                issue_w(stage ^ 1, 2 * (b + 1));
                issue_w(stage ^ 1, 2 * (b + 1) + 1);
                issue_b8(stage ^ 1, b + 1);
                cp_async_commit();
            }
            if (has_next) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();
            const uint32_t* wcur = wsmem[stage][warp_n];
            float acc0[4][4] = {};
            float acc1[4][4] = {};
#pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                uint32_t afA_lo[4], afA_hi[4], afB_lo[4], afB_hi[4];
#pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    const int i = 2 * d + tile;
                    const uint32_t* t0 = wcur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, a, tile == 0 ? afA_lo : afB_lo);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, a, tile == 0 ? afA_hi : afB_hi);
                }
                uint32_t af8_lo[4], af8_hi[4];
                af8_lo[0] = pack_fp8_row(afA_lo, lane, tig, false);
                af8_lo[1] = pack_fp8_row(afA_lo, lane, tig, true);
                af8_lo[2] = pack_fp8_row(afB_lo, lane, tig, false);
                af8_lo[3] = pack_fp8_row(afB_lo, lane, tig, true);
                af8_hi[0] = pack_fp8_row(afA_hi, lane, tig, false);
                af8_hi[1] = pack_fp8_row(afA_hi, lane, tig, true);
                af8_hi[2] = pack_fp8_row(afB_hi, lane, tig, false);
                af8_hi[3] = pack_fp8_row(afB_hi, lane, tig, true);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int tok = 32 * warp_m + 8 * g + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bsmem8[stage][tok][d * 32 + 4 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bsmem8[stage][tok][d * 32 + 16 + 4 * tig]);
                    mma16816_fp8(acc0[g], af8_lo, b0, b1);
                    mma16816_fp8(acc1[g], af8_hi, b0, b1);
                }
            }
            const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                const float s0 = __ldg(inv_b + c0);
                const float s1 = __ldg(inv_b + c1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = (j & 1) ? s1 : s0;
                    rh0[g][j] = fmaf(acc0[g][j], sc, rh0[g][j]);
                    rh1[g][j] = fmaf(acc1[g][j], sc, rh1[g][j]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_fp8_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint8_t bsmem8[2][128][128];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][512];     // 8 KiB (full 128-K block of trellis words)
    prompt_gemm_stage_fp8<Policy>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem8, wsmem);
}

// ---- FP8 pre-decode variant (inspired by the Muse Glimmer reference kernel's CTA wfrag): the 64-row x 128-K weight
// tile is decoded ONCE per CTA into a swizzled FP8 shared buffer, then each warp reads its m16n8k32 A fragments with a
// single ldmatrix.x4.  Removes the 4x duplicate decode across token warps and all pack shuffles/cvts.

__device__ __forceinline__ void ldsm4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

template<class Policy>
__device__ __forceinline__ void prompt_gemm_stage_fp8w(const PromptGemmArgs& a, unsigned bx, unsigned by,
                                                       unsigned tx, uint8_t (*bsmem8)[128][128],
                                                       uint32_t (*wsmem)[2][512], uint8_t (*wfrag)[128]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;
    const int warp_m = warp & 3;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + (size_t) (hidx & 1) * (size_t) n + w_idx,
                           src_w + w_idx);
        }
    };

    if (nb > 0) {
        issue_w(0, 0);
        issue_w(0, 1);
    }
    bk::pdl_wait();

    const uint8_t* hi8_m = a.hi8 + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const uint8_t* load_hi8_row = hi8_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b8 = [&](int stage, int blk) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi8_row + (size_t) blk * kHad);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem8[stage][load_tok_local] + load_half * 64 + q * 16);
            cp_async_cg_16(dst_b, src_b + load_half * 4 + q);
        }
    };

    // Decode task for this warp: 16-row band `dband` of the 64-row CTA tile, four k16 tiles dkt0..dkt0+3.
    const int dband = warp & 3;
    const int dgroup = dband >> 1;   // 32-row pair-row group
    const int dhalf = dband & 1;     // first / second 16 rows inside the group (t0 / t0+W)
    const int dkt0 = (warp >> 2) * 4;
    const int swz = gid & 7;         // row & 7 is the same for rows gid and gid+8 inside a 16-row band

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b8(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const bool has_next = (b + 1 < nb);
            if (has_next) {
                issue_w(stage ^ 1, 2 * (b + 1));
                issue_w(stage ^ 1, 2 * (b + 1) + 1);
                issue_b8(stage ^ 1, b + 1);
                cp_async_commit();
            }
            if (has_next) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();

            // ---- decode this warp's four (16-row x k16) weight tiles into swizzled FP8 bytes ----
            const uint32_t* wrow = wsmem[stage][dgroup];
            const int orow = 16 * dband + gid;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kt = dkt0 + j;
                const uint32_t* t = wrow + kt * n + (dhalf ? W : 0);
                uint32_t w0[LW::NW];
#pragma unroll
                for (int q = 0; q < LW::NW; ++q) w0[q] = t[lw.idx[q]];
                uint32_t af[4];
                Policy::frag(lw, w0, a, af);
                uint8_t* p0 = &wfrag[orow][(kt ^ swz) * 16 + 2 * tig];
                uint8_t* p1 = &wfrag[orow + 8][(kt ^ swz) * 16 + 2 * tig];
                *reinterpret_cast<uint16_t*>(p0) = half2_to_fp8x2_scaled(af[0]);
                *reinterpret_cast<uint16_t*>(p1) = half2_to_fp8x2_scaled(af[1]);
                *reinterpret_cast<uint16_t*>(p0 + 8) = half2_to_fp8x2_scaled(af[2]);
                *reinterpret_cast<uint16_t*>(p1 + 8) = half2_to_fp8x2_scaled(af[3]);
            }
            __syncthreads();

            float acc0[4][4] = {};
            float acc1[4][4] = {};
            const int lrow = lane & 15;
            const int lchunk = lane >> 4;
#pragma unroll 1
            for (int d = 0; d < 4; ++d) {
                uint32_t af8_lo[4], af8_hi[4];
                const int r0 = 32 * warp_n + lrow;
                const int r1 = r0 + 16;
                const int cc = 2 * d + lchunk;
                ldsm4_b16(af8_lo[0], af8_lo[1], af8_lo[2], af8_lo[3], &wfrag[r0][(cc ^ (r0 & 7)) * 16]);
                ldsm4_b16(af8_hi[0], af8_hi[1], af8_hi[2], af8_hi[3], &wfrag[r1][(cc ^ (r1 & 7)) * 16]);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int tok = 32 * warp_m + 8 * g + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bsmem8[stage][tok][d * 32 + 4 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bsmem8[stage][tok][d * 32 + 16 + 4 * tig]);
                    mma16816_fp8(acc0[g], af8_lo, b0, b1);
                    mma16816_fp8(acc1[g], af8_hi, b0, b1);
                }
            }
            const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                const float s0 = __ldg(inv_b + c0);
                const float s1 = __ldg(inv_b + c1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = (j & 1) ? s1 : s0;
                    rh0[g][j] = fmaf(acc0[g][j], sc, rh0[g][j]);
                    rh1[g][j] = fmaf(acc1[g][j], sc, rh1[g][j]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_fp8w_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint8_t bsmem8[2][128][128];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][512];     // 8 KiB
    alignas(16) __shared__ uint8_t wfrag[64][128];        // 8 KiB decoded FP8 weights (swizzled)
    prompt_gemm_stage_fp8w<Policy>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem8, wsmem, wfrag);
}

// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + fused down input transform -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

// Raw-int32 cuBLAS output -> per-row/per-token scales -> Hadamard-128 -> svh, writing a strip [row0, row0+strip)
// of the final fp32 output y [M x m.rows].
__global__ void __launch_bounds__(kHad) stq_prompt_out_i8_strip_kernel(
    const int32_t* __restrict__ raw, const float* __restrict__ wscale, const float* __restrict__ ascale,
    float* __restrict__ y, int64_t ld_y, const uint16_t* __restrict__ svh, int row0, int strip_rows) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int rl = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + rl;
    const float v = (float) raw[(size_t) t * (size_t) strip_rows + (size_t) rl] * wscale[rl] * ascale[t];
    y[(size_t) t * (size_t) ld_y + (size_t) r] = fwht128(v, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[r]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_kernel(const float* ug, const float* uu,
                                                                       const uint16_t* svh_g, const uint16_t* svh_u,
                                                                       int row0, int strip_rows, int total_rows, int M,
                                                                       float* y_f32, uint16_t* act_h,
                                                                       const uint16_t* down_suh, __half* down_hi,
                                                                       float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        split128_hi_t(dv, smax, down_hi, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x, threadIdx.x);
    }
}

// FP8 twin of stq_prompt_swiglu_strip_kernel: SwiGLU then down input Hadamard + E4M3 scaling into hi8.
__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_fp8_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u, int row0, int strip_rows,
    int total_rows, int M, float* y_f32, uint16_t* act_h, const uint16_t* down_suh, uint8_t* down_hi8,
    float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        split128_hi8_t(dv, smax, down_hi8, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x,
                       threadIdx.x);
    }
}

void validate_prompt_mat(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_prompt: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_prompt: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_prompt: invalid PAIR1 rate_n");
    if (M < 1 || M > sc.max_rows) throw std::invalid_argument("stq_prompt: M outside 1..max_rows");
}

template<bool ACC_F16>
void launch_prompt_gemm_t(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    const dim3 blk(32 * kPromptWarps);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<40>, ACC_F16>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<48>, ACC_F16>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<56>, ACC_F16>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<64>, ACC_F16>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<1>, ACC_F16>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<2>, ACC_F16>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm");
}

void launch_prompt_gemm_fp8(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    const dim3 blk(32 * kPromptWarps);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_fp8_kernel<StaticPromptPolicy<40>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_fp8_kernel<StaticPromptPolicy<48>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_fp8_kernel<StaticPromptPolicy<56>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_fp8_kernel<StaticPromptPolicy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_fp8_kernel<DynPromptPolicy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_fp8_kernel<DynPromptPolicy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm_fp8");
}

void launch_prompt_gemm_fp8w(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    const dim3 blk(32 * kPromptWarps);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_fp8w_kernel<StaticPromptPolicy<40>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_fp8w_kernel<StaticPromptPolicy<48>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_fp8w_kernel<StaticPromptPolicy<56>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_fp8w_kernel<StaticPromptPolicy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_fp8w_kernel<DynPromptPolicy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_fp8w_kernel<DynPromptPolicy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm_fp8w");
}

// Selects the FP8 GEMM kernel variant: register-decoded ("fp8*") or CTA pre-decoded ("fp8w*").
void launch_prompt_gemm_fp8_sel(const PromptGemmArgs& a, cudaStream_t st) {
    if (stq_prompt_fp8_smem()) launch_prompt_gemm_fp8w(a, st);
    else launch_prompt_gemm_fp8(a, st);
}

// ACC_F16 selection for the Fp16 prompt path (BASALT_STQ_PROMPT): FP16-accumulate block sums folded into FP32.
void launch_prompt_gemm_acc(const PromptGemmArgs& a, cudaStream_t st, bool acc16) {
    if (acc16) launch_prompt_gemm_t<true>(a, st);
    else launch_prompt_gemm_t<false>(a, st);
}

PromptGemmArgs make_prompt_args(const StqDenseMat& m0, const StqDenseMat* m1, const __half* hi, const float* inv,
                                float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    const PairRow pr = pair_row(m0.rate_n);
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.hi8 = reinterpret_cast<const uint8_t*>(hi);
    a.inv = inv;
    a.out = out;
    a.ld_y = ld_y;
    a.K = (int) m0.K;
    a.M = M;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    return a;
}

void run_swiglu_strips_fp16(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                            const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                            const uint16_t* down_suh, __half* down_hi, float* down_inv,
                            const StqPromptScratch& sc, cudaStream_t st) {
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_fp16_in_kernel, dim3((unsigned) M), dim3(kNormThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, hi_in, sc.inv_in,
                       (int) gate.K, M);
        check_cuda("stq_prompt_norm_fp16_in");
    } else {
        bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, hi_in, sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_in_gu");
    }
    const int F = (int) gate.rows;
    const bool acc16 = stq_prompt_f16acc_level() >= 1;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch_prompt_gemm_acc(make_prompt_args(gate, &up, hi_in, sc.inv_in, sc.u_gu, strip, M, f0, strip), st,
                                   acc16);
        } else {
            launch_prompt_gemm_acc(make_prompt_args(gate, nullptr, hi_in, sc.inv_in, ug, strip, M, f0, strip), st,
                                   acc16);
            launch_prompt_gemm_acc(make_prompt_args(up, nullptr, hi_in + (size_t) M * (size_t) gate.K,
                                                    sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M,
                                                    f0, strip),
                                   st, acc16);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip");
    }
}

void run_swiglu_strips_fp8(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                           const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                           const uint16_t* down_suh, uint8_t* down_hi8, float* down_inv,
                           const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* hi8_in = reinterpret_cast<uint8_t*>(sc.hi_in);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_fp8_in_kernel, dim3((unsigned) M), dim3(kNormThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, hi8_in, sc.inv_in,
                       (int) gate.K, M);
        check_cuda("stq_prompt_norm_fp8_in");
    } else {
        bk::launch_pdl(stq_prompt_in_fp8_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0,
                       st, x, x_bf16, gate.suh, up.suh, hi8_in, sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_in_fp8_gu");
    }
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch_prompt_gemm_fp8_sel(make_prompt_args(gate, &up, reinterpret_cast<__half*>(hi8_in), sc.inv_in,
                                                    sc.u_gu, strip, M, f0, strip),
                                   st);
        } else {
            launch_prompt_gemm_fp8_sel(make_prompt_args(gate, nullptr, reinterpret_cast<__half*>(hi8_in), sc.inv_in, ug,
                                                    strip, M, f0, strip),
                                   st);
            launch_prompt_gemm_fp8_sel(make_prompt_args(up, nullptr,
                                                    reinterpret_cast<__half*>(hi8_in + (size_t) M * (size_t) gate.K),
                                                    sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M, f0,
                                                    strip),
                                   st);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_fp8_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                       0, st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi8,
                       down_inv);
        check_cuda("stq_prompt_swiglu_strip_fp8");
    }
}

// ---- INT8 (W8A8, mma.m16n8k32 s8) prompt path ("BASALT_STQ_PROMPT=i8"): the STQ trellis of a matrix strip is decoded
// ONCE per chunk into int8 rows with one scale per row (instead of being re-decoded and widened to FP8 per token tile),
// the Hadamard-rotated activations are rounded to int8 rows with one scale per token, and the product runs on the int8
// tensor cores (basalt::prefill::i8, twice the FP8-with-FP32-accumulate rate on Ada). Output keeps the usual FWHT*svh.

__device__ __forceinline__ float block_max_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) m = fmaxf(m, part[i]);
        total = m;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ uint16_t stq_i8_pair(float lo, float hi, float inv) {
    int a = __float2int_rn(lo * inv), b = __float2int_rn(hi * inv);
    a = max(-127, min(127, a));
    b = max(-127, min(127, b));
    return (uint16_t) ((a & 0xff) | ((b & 0xff) << 8));
}

// One CTA per token: optional RMS norm, Hadamard-128 * suh per 128-block, per-token int8 row quantization for 1 or 2
// matrices (gate.suh / up.suh) into plain row-major codes [M][K] + scales [M]. K <= 8 * 8 * 128 = 8192.
template<bool NORM>
__global__ void __launch_bounds__(kNormThreads) stq_prompt_in_i8_kernel(
    const void* x, bool x_bf16, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    int8_t* codes0, int8_t* codes1, float* scale0, float* scale1, int K, int M) {
    __shared__ float sm[8][kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    float xv[kNormHeld];
    float inv_rms = 1.f;
    if constexpr (NORM) {
        const float* xr = static_cast<const float*>(x) + (size_t) t * (size_t) K;
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < kNormHeld; ++j) {
            const int blk = j * 8 + grp;
            if (blk < nb) {
                const float v = xr[(size_t) blk * kHad + (size_t) i128];
                xv[j] = v;
                ss += v * v;
            } else {
                xv[j] = 0.f;
            }
        }
        inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    }
    const int n_mat = suh1 ? 2 : 1;
    for (int m = 0; m < n_mat; ++m) {
        const uint16_t* suh = m == 0 ? suh0 : suh1;
        int8_t* codes = m == 0 ? codes0 : codes1;
        float* sc = m == 0 ? scale0 : scale1;
        float vh[kNormHeld];
        float mx = 0.f;
#pragma unroll
        for (int j = 0; j < kNormHeld; ++j) {
            if (j < n_iter) {
                const int blk = j * 8 + grp;
                const bool live = blk < nb;
                const int idx = live ? blk * kHad + i128 : 0;
                float xn;
                if constexpr (NORM) xn = live ? xv[j] * inv_rms * norm_w[idx] : 0.f;
                else xn = live ? load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) idx) : 0.f;
                const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
                const float v = fwht128(xn * sv, sm[grp], i128);
                vh[j] = v;
                mx = fmaxf(mx, fabsf(v));
            }
        }
        const float amax = block_max_1024(mx);
        const float inv = amax > 0.f ? 127.0f / amax : 0.f;
#pragma unroll
        for (int j = 0; j < kNormHeld; ++j) {
            if (j < n_iter) {
                const int blk = j * 8 + grp;
                if (blk < nb) {
                    int q = __float2int_rn(vh[j] * inv);
                    q = max(-127, min(127, q));
                    codes[(size_t) t * (size_t) K + (size_t) blk * kHad + (size_t) i128] = (int8_t) q;
                }
            }
        }
        if (tid == 0) sc[t] = amax > 0.f ? amax / 127.0f : 0.f;
    }
}

// Decode one 64-row strip of an STQ matrix (rows row0..row0+strip_rows) into int8 rows + one scale per row. Two passes
// over the trellis (amax per row, then quantize); 8 warps = the same 4 bands x 2 k-halves assignment as the FP8 decode.
template<class Policy>
__global__ void __launch_bounds__(256) stq_weights_to_i8_kernel(PromptGemmArgs a, int8_t* __restrict__ codes,
                                                               float* __restrict__ scales) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int block_n = (int) blockIdx.x;
    const int dband = warp & 3, dgroup = dband >> 1, dhalf = dband & 1, dkt0 = (warp >> 2) * 4;
    const int orow = 16 * dband + gid;
    const uint32_t* w0p = a.w0 + (size_t) ((a.row0 >> 5) + 2 * block_n + dgroup) * (size_t) kt_n * (size_t) n;
    __shared__ float amax_w[8][16];
    __shared__ float rinv[64];
    float mlo = 0.f, mhi = 0.f;
    for (int b = 0; b < nb; ++b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kt = dkt0 + j;
            const uint32_t* t = w0p + (size_t) (8 * b + kt) * (size_t) n + (dhalf ? W : 0);
            uint32_t w0[LW::NW];
#pragma unroll
            for (int q = 0; q < LW::NW; ++q) w0[q] = __ldg(t + lw.idx[q]);
            uint32_t af[4];
            Policy::frag(lw, w0, a, af);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&af[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&af[1]));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&af[2]));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&af[3]));
            mlo = fmaxf(mlo, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f2.x), fabsf(f2.y))));
            mhi = fmaxf(mhi, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, o));
        mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, o));
    }
    if (tig == 0) {
        amax_w[warp][gid] = mlo;
        amax_w[warp][8 + gid] = mhi;
    }
    __syncthreads();
    if (tid < 64) {
        const int db = tid >> 4, g = tid & 7, hi = (tid >> 3) & 1;
        const float mx = fmaxf(amax_w[db][g + 8 * hi], amax_w[db + 4][g + 8 * hi]);
        rinv[tid] = mx > 0.f ? 127.0f / mx : 0.f;
        scales[64 * block_n + tid] = mx > 0.f ? mx / 127.0f : 0.f;
    }
    __syncthreads();
    const float invl = rinv[orow], invh = rinv[orow + 8];
    const int grow = 64 * block_n + orow;
    int8_t* rowlo = codes + (size_t) grow * (size_t) a.K;
    int8_t* rowhi = codes + (size_t) (grow + 8) * (size_t) a.K;
    for (int b = 0; b < nb; ++b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kt = dkt0 + j;
            const uint32_t* t = w0p + (size_t) (8 * b + kt) * (size_t) n + (dhalf ? W : 0);
            uint32_t w0[LW::NW];
#pragma unroll
            for (int q = 0; q < LW::NW; ++q) w0[q] = __ldg(t + lw.idx[q]);
            uint32_t af[4];
            Policy::frag(lw, w0, a, af);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&af[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&af[1]));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&af[2]));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&af[3]));
            const int kbase = (8 * b + kt) * 16 + 2 * tig;
            *reinterpret_cast<uint16_t*>(rowlo + kbase) = stq_i8_pair(f0.x, f0.y, invl);
            *reinterpret_cast<uint16_t*>(rowhi + kbase) = stq_i8_pair(f1.x, f1.y, invh);
            *reinterpret_cast<uint16_t*>(rowlo + kbase + 8) = stq_i8_pair(f2.x, f2.y, invl);
            *reinterpret_cast<uint16_t*>(rowhi + kbase + 8) = stq_i8_pair(f3.x, f3.y, invh);
        }
    }
}

// Split-K variant of the trellis->int8 weight conversion: the original kernel launches only strip_rows/64 blocks
// (32 blocks for a 2048-row strip), leaving most of the 70-SM 4080 idle. Split the K-blocks across grid.y so
// ~256 blocks run concurrently; pass 1 writes per-split row amax into a tiny scratch buffer and pass 2 reduces the
// amax and quantizes the same K slice. Arithmetic and scales are identical to the single-block-per-64-rows version.
template<class Policy>
__global__ void __launch_bounds__(256) stq_weights_amax_kernel(PromptGemmArgs a, float* __restrict__ part, int split) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int block_n = (int) blockIdx.x, sid = (int) blockIdx.y;
    const int nb0 = nb * sid / split, nb1 = nb * (sid + 1) / split;
    const int dband = warp & 3, dgroup = dband >> 1, dhalf = dband & 1, dkt0 = (warp >> 2) * 4;
    const int orow = 16 * dband + gid;
    const uint32_t* w0p = a.w0 + (size_t) ((a.row0 >> 5) + 2 * block_n + dgroup) * (size_t) kt_n * (size_t) n;
    __shared__ float amax_w[8][16];
    float mlo = 0.f, mhi = 0.f;
    for (int b = nb0; b < nb1; ++b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kt = dkt0 + j;
            const uint32_t* t = w0p + (size_t) (8 * b + kt) * (size_t) n + (dhalf ? W : 0);
            uint32_t w0[LW::NW];
#pragma unroll
            for (int q = 0; q < LW::NW; ++q) w0[q] = __ldg(t + lw.idx[q]);
            uint32_t af[4];
            Policy::frag(lw, w0, a, af);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&af[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&af[1]));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&af[2]));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&af[3]));
            mlo = fmaxf(mlo, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f2.x), fabsf(f2.y))));
            mhi = fmaxf(mhi, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, o));
        mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, o));
    }
    if (tig == 0) {
        amax_w[warp][gid] = mlo;
        amax_w[warp][8 + gid] = mhi;
    }
    __syncthreads();
    if (tid < 64) {
        const int db = tid >> 4, g = tid & 7, hi = (tid >> 3) & 1;
        const float mx = fmaxf(amax_w[db][g + 8 * hi], amax_w[db + 4][g + 8 * hi]);
        part[((size_t) block_n * split + sid) * 64 + tid] = mx;
    }
    (void) orow;
}

template<class Policy>
__global__ void __launch_bounds__(256) stq_weights_quant_kernel(PromptGemmArgs a, const float* __restrict__ part,
                                                              int split, int8_t* __restrict__ codes,
                                                              float* __restrict__ scales) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int block_n = (int) blockIdx.x, sid = (int) blockIdx.y;
    const int nb0 = nb * sid / split, nb1 = nb * (sid + 1) / split;
    const int dband = warp & 3, dgroup = dband >> 1, dhalf = dband & 1, dkt0 = (warp >> 2) * 4;
    const int orow = 16 * dband + gid;
    const uint32_t* w0p = a.w0 + (size_t) ((a.row0 >> 5) + 2 * block_n + dgroup) * (size_t) kt_n * (size_t) n;
    __shared__ float rinv[64];
    if (tid < 64) {
        float mx = 0.f;
        for (int s = 0; s < split; ++s)
            mx = fmaxf(mx, part[((size_t) block_n * split + s) * 64 + tid]);
        rinv[tid] = mx > 0.f ? 127.0f / mx : 0.f;
        if (sid == 0) scales[64 * block_n + tid] = mx > 0.f ? mx / 127.0f : 0.f;
    }
    __syncthreads();
    const float invl = rinv[orow], invh = rinv[orow + 8];
    const int grow = 64 * block_n + orow;
    int8_t* rowlo = codes + (size_t) grow * (size_t) a.K;
    int8_t* rowhi = codes + (size_t) (grow + 8) * (size_t) a.K;
    for (int b = nb0; b < nb1; ++b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kt = dkt0 + j;
            const uint32_t* t = w0p + (size_t) (8 * b + kt) * (size_t) n + (dhalf ? W : 0);
            uint32_t w0[LW::NW];
#pragma unroll
            for (int q = 0; q < LW::NW; ++q) w0[q] = __ldg(t + lw.idx[q]);
            uint32_t af[4];
            Policy::frag(lw, w0, a, af);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&af[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&af[1]));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&af[2]));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&af[3]));
            const int kbase = (8 * b + kt) * 16 + 2 * tig;
            *reinterpret_cast<uint16_t*>(rowlo + kbase) = stq_i8_pair(f0.x, f0.y, invl);
            *reinterpret_cast<uint16_t*>(rowhi + kbase) = stq_i8_pair(f1.x, f1.y, invh);
            *reinterpret_cast<uint16_t*>(rowlo + kbase + 8) = stq_i8_pair(f2.x, f2.y, invl);
            *reinterpret_cast<uint16_t*>(rowhi + kbase + 8) = stq_i8_pair(f3.x, f3.y, invh);
        }
    }
}

static float* stq_part_buffer(cudaStream_t st, int need_floats) {
    struct Entry { cudaStream_t st; float* p; int cap; };
    static Entry entries[8];
    static int n = 0;
    for (int i = 0; i < n; ++i)
        if (entries[i].st == st) {
            if (entries[i].cap < need_floats) throw std::runtime_error("stq part buffer grew unexpectedly");
            return entries[i].p;
        }
    if (n >= 8) throw std::runtime_error("stq part buffer: too many streams");
    float* p = nullptr;
    const int cap = std::max(need_floats, 32768);
    if (cudaMalloc((void**) &p, (size_t) cap * sizeof(float)) != cudaSuccess || p == nullptr)
        throw std::runtime_error("stq part buffer: cudaMalloc failed");
    entries[n++] = {st, p, cap};
    return p;
}

void launch_stq_weights_to_i8(const StqDenseMat& m, int row0, int strip_rows, int8_t* codes, float* scales,
                              cudaStream_t st) {
    const PromptGemmArgs a = make_prompt_args(m, nullptr, nullptr, nullptr, nullptr, 0, 0, row0, strip_rows);
    const int row_blocks = strip_rows / 64;
    static const int split = [] {
        const char* e = std::getenv("BASALT_STQ_CONV_SPLIT");
        int v = e ? std::atoi(e) : 8;
        return std::max(1, std::min(16, v));
    }();
    if (split > 1 && row_blocks > 0) {
        float* part = stq_part_buffer(st, row_blocks * split * 64);
        const dim3 grd((unsigned) row_blocks, (unsigned) split), blk(256);
        auto run = [&](auto policy) {
            using P = decltype(policy);
            bk::launch_pdl(stq_weights_amax_kernel<P>, grd, blk, 0, st, a, part, split);
            bk::launch_pdl(stq_weights_quant_kernel<P>, grd, blk, 0, st, a, part, split, codes, scales);
        };
        switch (a.n) {
            case 40: run(StaticPromptPolicy<40>{}); break;
            case 48: run(StaticPromptPolicy<48>{}); break;
            case 56: run(StaticPromptPolicy<56>{}); break;
            case 64: run(StaticPromptPolicy<64>{}); break;
            default:
                if (a.n <= 42) run(DynPromptPolicy<1>{});
                else run(DynPromptPolicy<2>{});
                break;
        }
        check_cuda("stq_weights_to_i8_split");
        return;
    }
    const dim3 grd((unsigned) row_blocks), blk(256);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_weights_to_i8_kernel<StaticPromptPolicy<40>>, grd, blk, 0, st, a, codes, scales); break;
        case 48: bk::launch_pdl(stq_weights_to_i8_kernel<StaticPromptPolicy<48>>, grd, blk, 0, st, a, codes, scales); break;
        case 56: bk::launch_pdl(stq_weights_to_i8_kernel<StaticPromptPolicy<56>>, grd, blk, 0, st, a, codes, scales); break;
        case 64: bk::launch_pdl(stq_weights_to_i8_kernel<StaticPromptPolicy<64>>, grd, blk, 0, st, a, codes, scales); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_weights_to_i8_kernel<DynPromptPolicy<1>>, grd, blk, 0, st, a, codes, scales);
            else bk::launch_pdl(stq_weights_to_i8_kernel<DynPromptPolicy<2>>, grd, blk, 0, st, a, codes, scales);
            break;
    }
    check_cuda("stq_weights_to_i8");
}

// SwiGLU of a gate/up strip, then the down input Hadamard-128 written as plain row-major fp16 [M][F] (i8::quantize
// rounds it to int8 rows with a per-token scale).
__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_i8_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u, int row0, int strip_rows,
    int total_rows, int M, float* y_f32, uint16_t* act_h, const uint16_t* down_suh, __half* down_f16,
    const int32_t* raw_g, const int32_t* raw_u, const float* ws_g,
    const float* ws_u, const float* as_g, const float* as_u) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float g_in = raw_g ? (float) raw_g[idx_s] * ws_g[r_local] * as_g[t] : ug[idx_s];
    const float u_in = raw_u ? (float) raw_u[idx_s] * ws_u[r_local] * as_u[t] : uu[idx_s];
    const float gv = fwht128(g_in, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(u_in, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_f16) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        down_f16[(size_t) t * (size_t) total_rows + (size_t) r] = __float2half_rn(dv);
    }
}

// Optional fine-grained profiler for the INT8 MLP path (BASALT_STQ_PROF2=1): records stream events at phase
// boundaries without synchronising until the end of the layer.
struct I8Prof2 {
    bool on = false;
    cudaEvent_t ev[64]{};
    int n = 0;
    I8Prof2() {
        on = std::getenv("BASALT_STQ_PROF2") != nullptr;
        if (on)
            for (auto& e : ev) cudaEventCreate(&e);
    }
    void begin() { n = 0; }
    void mark(cudaStream_t st) {
        if (on && n < 64) cudaEventRecord(ev[n++], st);
    }
    float ms(int a, int b) {
        if (!on || a < 0 || b >= n) return 0.f;
        cudaEventSynchronize(ev[b]);
        float v = 0.f;
        cudaEventElapsedTime(&v, ev[a], ev[b]);
        return v;
    }
};
I8Prof2& i8_prof2() {
    static I8Prof2 p;
    return p;
}

// Side stream + events for overlapping the trellis->int8 weight conversion of strip i+1 with the GEMM of strip i
// (double-buffered i8_w / i8_w2).  Disabled with BASALT_STQ_OVERLAP=0.
struct I8ConvPipe {
    cudaStream_t st = nullptr;
    cudaEvent_t conv[2] = {nullptr, nullptr};
    cudaEvent_t gemm[2] = {nullptr, nullptr};
    bool on = true;
};
I8ConvPipe& i8_conv_pipe() {
    static I8ConvPipe p = [] {
        I8ConvPipe q;
        const char* e = std::getenv("BASALT_STQ_OVERLAP");
        q.on = (e && e[0] == '1');   // full strip-overlap mode off by default (steals SMs from the GEMM)
        cudaStreamCreateWithFlags(&q.st, cudaStreamNonBlocking);
        for (int i = 0; i < 2; ++i) {
            cudaEventCreateWithFlags(&q.conv[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&q.gemm[i], cudaEventDisableTiming);
        }
        if (!q.st) q.on = false;
        return q;
    }();
    return p;
}

// cuBLAS strip pipeline: converts strip i+1's int8 weights on side streams while cuBLAS GEMM of strip i runs on the
// main stream (double-buffered i8_w / i8_w2).  Separate from I8ConvPipe so the legacy overlap switch stays intact.
struct I8CbPipe {
    cudaStream_t st = nullptr, st2 = nullptr;
    cudaEvent_t sync = nullptr;
    cudaEvent_t conv[2] = {}, conv2[2] = {}, done[2] = {};
    bool ok = false;
};
I8CbPipe& i8_cb_pipe() {
    static I8CbPipe p = [] {
        I8CbPipe q;
        if (cudaStreamCreateWithFlags(&q.st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&q.st2, cudaStreamNonBlocking) != cudaSuccess)
            return q;
        cudaEventCreateWithFlags(&q.sync, cudaEventDisableTiming);
        for (int i = 0; i < 2; ++i) {
            cudaEventCreateWithFlags(&q.conv[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&q.conv2[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&q.done[i], cudaEventDisableTiming);
        }
        q.ok = true;
        return q;
    }();
    return p;
}

// y[strip rows] += W_int8 * act for one matrix, converting the trellis strip by strip so the int8 weight buffer stays
// one strip wide (kStripRows rows); when the pipes are on, strip i+1 converts on the side stream into the other buffer.
void stq_i8_gemm_run(const StqDenseMat& m, const int8_t* act, const float* act_scales, float* y, int64_t ld_y, int M,
                     int8_t* w8, float* w8s, int8_t* w8b, float* w8sb, cudaStream_t st) {
    I8ConvPipe& pp = i8_conv_pipe();
    int8_t* bufs[2] = {w8, w8 ? w8b : nullptr};
    float* sbs[2] = {w8s, w8s ? w8sb : nullptr};
    const bool ov = pp.on && w8b && w8sb;
    const int64_t rows = m.rows, kStrip = StqPromptScratch::kStripRows;
    const int nS = (int) ((rows + kStrip - 1) / kStrip);
    const auto strip_of = [&](int i) { return (int) std::min<int64_t>(kStrip, rows - (int64_t) i * kStrip); };
    if (ov) {
        cudaStreamWaitEvent(pp.st, pp.gemm[0], 0);
        cudaStreamWaitEvent(pp.st, pp.gemm[1], 0);
        if (nS > 0) {
            launch_stq_weights_to_i8(m, 0, strip_of(0), bufs[0], sbs[0], pp.st);
            cudaEventRecord(pp.conv[0], pp.st);
        }
    }
    for (int i = 0; i < nS; ++i) {
        const int r0 = (int) ((int64_t) i * kStrip);
        const int strip = strip_of(i);
        const int slot = ov ? (i & 1) : 0;
        if (ov) {
            if (i + 1 < nS) {
                const int ns = (i + 1) & 1;
                if (i >= 1) cudaStreamWaitEvent(pp.st, pp.gemm[ns], 0);
                launch_stq_weights_to_i8(m, (int) ((int64_t) (i + 1) * kStrip), strip_of(i + 1), bufs[ns], sbs[ns], pp.st);
                cudaEventRecord(pp.conv[ns], pp.st);
            }
            cudaStreamWaitEvent(st, pp.conv[i & 1], 0);
        } else {
            launch_stq_weights_to_i8(m, r0, strip, bufs[0], sbs[0], st);
        }
        const int8_t* w8 = bufs[slot];
        const float* w8s = sbs[slot];
        if (std::getenv("BASALT_STQ_I8_DBG") && r0 == 0) {
            static int wdbg_n = 0;
            if (wdbg_n < 3) {
                ++wdbg_n;
                cudaStreamSynchronize(st);
                float* hs = new float[strip];
                cudaMemcpy(hs, w8s, (size_t) strip * sizeof(float), cudaMemcpyDeviceToHost);
                std::string sc;
                for (int q = 0; q < strip; q += 64) sc += hs[q] > 0.f ? "." : "0";
                int8_t* hc = new int8_t[(size_t) strip * (size_t) m.K];
                cudaMemcpy(hc, w8, (size_t) strip * (size_t) m.K, cudaMemcpyDeviceToHost);
                std::string nz;
                for (int q = 0; q < strip; q += 64) {
                    int c = 0;
                    for (int i = 0; i < 64 * (int) m.K; ++i) c += hc[(size_t) q * (size_t) m.K + i] != 0;
                    nz += c > 0 ? "." : "0";
                }
                fprintf(stderr, "[i8wdbg] K=%d strip=%d scale64: %s | nz64: %s | s[0..3]=%g,%g,%g,%g\n", (int) m.K, strip,
                        sc.c_str(), nz.c_str(), hs[0], hs[1], hs[2], hs[3]);
                delete[] hs;
                delete[] hc;
            }
        }
        const basalt::prefill::i8::Segment seg{w8, strip, y + r0, ld_y, w8s};
        basalt::prefill::i8::gemm_segmented(&seg, 1, m.K, act, M, basalt::prefill::i8::Epilogue::Store, st, nullptr, 0,
                                            act_scales);
        if (ov) cudaEventRecord(pp.gemm[slot], st);
        static const bool dbg = std::getenv("BASALT_STQ_I8_DBG") != nullptr;
        static int dbg_n = 0;
        if (dbg && dbg_n < 4 && r0 == 0) {
            ++dbg_n;
            cudaStreamSynchronize(st);
            const int K = (int) m.K, M2 = M;
            int8_t* hw = new int8_t[(size_t) 8 * K];
            float hws[8];
            cudaMemcpy(hw, w8, (size_t) 8 * (size_t) K, cudaMemcpyDeviceToHost);
            cudaMemcpy(hws, w8s, 8 * sizeof(float), cudaMemcpyDeviceToHost);
            int8_t* ha = new int8_t[(size_t) 2 * K];
            float has[2];
            cudaMemcpy(ha, act, (size_t) 2 * (size_t) K, cudaMemcpyDeviceToHost);
            cudaMemcpy(has, act_scales, 2 * sizeof(float), cudaMemcpyDeviceToHost);
            float* hy = new float[(size_t) 2 * (size_t) ld_y];
            cudaMemcpy(hy, y, (size_t) 2 * (size_t) ld_y * sizeof(float), cudaMemcpyDeviceToHost);
            fprintf(stderr, "[i8dbg] call=%d M=%d K=%d rows=%d ld=%lld strip=%d a_sc=%g,%g w_sc=%g,%g,%g,%g\n", dbg_n,
                    M, K, (int) m.rows, (long long) ld_y, strip, has[0], has[1], hws[0], hws[1], hws[2], hws[3]);
            {
                const basalt::prefill::i8::Segment s0{w8, strip, y + r0, ld_y, w8s};
                const basalt::prefill::i8::Route rt = basalt::prefill::i8::route(&s0, 1, m.K, M,
                                                                                basalt::prefill::i8::Epilogue::Store, 0);
                cudaStreamSynchronize(st);
                float* ht = new float[(size_t) ld_y];
                cudaMemcpy(ht, y, (size_t) ld_y * sizeof(float), cudaMemcpyDeviceToHost);
                std::string mp;
                for (int q = 0; q < strip; q += 128) {
                    float rm = 0.f;
                    for (int j = q; j < q + 128; ++j) rm = std::max(rm, fabsf(ht[j]));
                    mp += rm == 0.f ? "0" : ".";
                }
                fprintf(stderr, "[i8dbg] route bt=%d br=%d splits=%d sk=%d wide=%d persist=%d | strip map t0: %s\n",
                        rt.bt, rt.br, rt.splits, rt.sk_ctas, rt.wide, (int) rt.persistent, mp.c_str());
                delete[] ht;
            }
            int nzero_w = 0, nzero_a = 0;
            for (int i = 0; i < 8 * K; ++i) nzero_w += hw[i] == 0;
            for (int i = 0; i < 2 * K; ++i) nzero_a += ha[i] == 0;
            fprintf(stderr, "[i8dbg] zero_frac w=%.3f a=%.3f\n", (double) nzero_w / (8.0 * K),
                    (double) nzero_a / (2.0 * K));
            for (int t = 0; t < 2; ++t)
                for (int r = 0; r < 2; ++r) {
                    int acc = 0;
                    for (int k = 0; k < K; ++k) acc += (int) ha[(size_t) t * K + k] * (int) hw[(size_t) r * K + k];
                    const float ref = (float) acc * has[t] * hws[r];
                    const float got = hy[(size_t) t * ld_y + r];
                    fprintf(stderr, "[i8dbg] t=%d r=%d gpu=%.6g cpu=%.6g\n", t, r, got, ref);
                }
            delete[] hw;
            delete[] ha;
            delete[] hy;
        }
    }
    check_cuda("stq_i8_gemm");
}

void run_stq_i8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, cudaStream_t st) {
    if (m.K > 8192 || !sc.i8_w || !sc.i8_w_scale) throw std::invalid_argument("stq_prompt_i8_gemm: shape or scratch");
    const int K = (int) m.K;
    static const bool dbg = std::getenv("BASALT_STQ_I8_DBG") != nullptr;
    if (dbg && M <= 512) {
        cudaStreamSynchronize(st);
        const int nn = M * K;
        float* hx = new float[nn];
        cudaMemcpy(hx, x, (size_t) nn * sizeof(float), cudaMemcpyDeviceToHost);
        int nan = 0;
        for (int i = 0; i < nn; ++i) nan += !(hx[i] == hx[i]);
        fprintf(stderr, "[i8dbg-in] M=%d K=%d bf16=%d nan=%d x0..3=%g,%g,%g,%g\n", M, K, (int) x_bf16, nan, hx[0],
                hx[1], hx[2], hx[3]);
        delete[] hx;
    }
    int8_t* codes = reinterpret_cast<int8_t*>(sc.hi_in);
    bk::launch_pdl(stq_prompt_in_i8_kernel<false>, dim3((unsigned) M), dim3(kNormThreads), 0, st, x, x_bf16, nullptr,
                   0.f, m.suh, nullptr, codes, nullptr, sc.inv_in, nullptr, K, M);
    check_cuda("stq_prompt_i8_in");
    bool cb_done = false;
    I8CbPipe& cp = i8_cb_pipe();
    if (sc.u_gu && i8_cublas_handle() && cp.ok && sc.i8_w2 && sc.i8_w_scale2) {
        const int64_t kStrip = StqPromptScratch::kStripRows;
        const int nS = (int) ((m.rows + kStrip - 1) / kStrip);
        int8_t* wb[2] = {sc.i8_w, sc.i8_w2};
        float* sb[2] = {sc.i8_w_scale, sc.i8_w_scale2};
        const auto strip_of = [&](int i) { return (int) std::min<int64_t>(kStrip, m.rows - (int64_t) i * kStrip); };
        const auto launch_conv = [&](int i) {
            const int sl = i & 1;
            launch_stq_weights_to_i8(m, (int) ((int64_t) i * kStrip), strip_of(i), wb[sl], sb[sl], cp.st);
            cudaEventRecord(cp.conv[sl], cp.st);
        };
        cudaEventRecord(cp.sync, st);
        cudaStreamWaitEvent(cp.st, cp.sync, 0);
        if (nS > 0) launch_conv(0);
        bool ok = true;
        for (int i = 0; i < nS && ok; ++i) {
            const int sl = i & 1;
            const int r0 = (int) ((int64_t) i * kStrip);
            const int strip = strip_of(i);
            cudaStreamWaitEvent(st, cp.conv[sl], 0);
            int32_t* raw = reinterpret_cast<int32_t*>(sc.u_gu);
            if (!i8_cublas_gemm_raw(wb[sl], strip, K, codes, M, raw, st)) {
                ok = false;
                break;
            }
            cudaEventRecord(cp.done[sl], st);
            bk::launch_pdl(stq_prompt_out_i8_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                           0, st, raw, sb[sl], sc.inv_in, y, ld_y, m.svh, r0, strip);
            if (i + 1 < nS) {
                const int ns = (i + 1) & 1;
                if (i >= 1) cudaStreamWaitEvent(cp.st, cp.done[ns], 0);
                launch_conv(i + 1);
            }
        }
        if (!ok) {
            cudaStreamSynchronize(cp.st);
            cudaStreamSynchronize(cp.st2);
        }
        cb_done = ok;
    }
    if (!cb_done) {
        stq_i8_gemm_run(m, codes, sc.inv_in, y, ld_y, M, sc.i8_w, sc.i8_w_scale, sc.i8_w2, sc.i8_w_scale2, st);
        bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                       y, m.svh, ld_y);
    }
    check_cuda("stq_prompt_i8_out");
    if (dbg && M <= 512) {
        cudaStreamSynchronize(st);
        const int nn = M * (int) m.rows;
        float* hy = new float[nn];
        cudaMemcpy(hy, y, (size_t) M * (size_t) ld_y * sizeof(float), cudaMemcpyDeviceToHost);
        int nan = 0;
        float mx = 0.f;
        for (int t = 0; t < M; ++t)
            for (int r = 0; r < (int) m.rows; ++r) {
                const float v = hy[(size_t) t * ld_y + r];
                nan += !(v == v);
                mx = fmaxf(mx, fabsf(v));
            }
        fprintf(stderr, "[i8dbg-out] M=%d rows=%d nan=%d maxabs=%g y00..3=%g,%g,%g,%g\n", M, (int) m.rows, nan, mx,
                hy[0], hy[1], hy[2], hy[3]);
        delete[] hy;
    }
}

void run_stq_i8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, const float* norm_w,
                       float eps, int M, float* y_f32, uint16_t* act_h, const uint16_t* down_suh, __half* down_f16,
                       const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    if (K > 8192 || !sc.i8_w || !sc.i8_w_scale) throw std::invalid_argument("stq_prompt_i8_swiglu: shape or scratch");
    int8_t* hi8 = reinterpret_cast<int8_t*>(sc.hi_in);
    float* scale0 = sc.inv_in;
    float* scale1 = sc.inv_in + (size_t) M;
    I8Prof2& p2 = i8_prof2();
    p2.begin();
    p2.mark(st);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_in_i8_kernel<true>, dim3((unsigned) M), dim3(kNormThreads), 0, st, x, false, norm_w, eps,
                       gate.suh, up.suh, hi8, hi8 + (size_t) M * (size_t) K, scale0, scale1, K, M);
        check_cuda("stq_prompt_norm_i8_in");
    } else {
        bk::launch_pdl(stq_prompt_in_i8_kernel<false>, dim3((unsigned) M), dim3(kNormThreads), 0, st, x, x_bf16, nullptr,
                       0.f, gate.suh, up.suh, hi8, hi8 + (size_t) M * (size_t) K, scale0, scale1, K, M);
        check_cuda("stq_prompt_i8_in_gu");
    }
    p2.mark(st);
    const int F = (int) gate.rows;
    I8ConvPipe& pp = i8_conv_pipe();
    const bool ov = pp.on && sc.i8_w2 && sc.i8_w_scale2;
    const int64_t kStrip = StqPromptScratch::kStripRows;
    const int nS = (int) ((F + kStrip - 1) / kStrip);
    const bool use_cb = !ov && sc.u_gu != nullptr && i8_cublas_handle() != nullptr;
    const auto strip_of = [&](int i) { return (int) std::min<int64_t>(kStrip, F - (int64_t) i * kStrip); };
    int8_t* gb[2] = {sc.i8_w, sc.i8_w2};
    int8_t* ub[2] = {sc.i8_w ? sc.i8_w + (size_t) kStrip * (size_t) sc.max_e : nullptr,
                     sc.i8_w2 ? sc.i8_w2 + (size_t) kStrip * (size_t) sc.max_e : nullptr};
    float* gs[2] = {sc.i8_w_scale, sc.i8_w_scale2};
    float* us[2] = {sc.i8_w_scale ? sc.i8_w_scale + kStrip : nullptr, sc.i8_w_scale2 ? sc.i8_w_scale2 + kStrip : nullptr};
    if (ov) {
        cudaStreamWaitEvent(pp.st, pp.gemm[0], 0);
        cudaStreamWaitEvent(pp.st, pp.gemm[1], 0);
        if (nS > 0) {
            launch_stq_weights_to_i8(gate, 0, strip_of(0), gb[0], gs[0], pp.st);
            launch_stq_weights_to_i8(up, 0, strip_of(0), ub[0], us[0], pp.st);
            cudaEventRecord(pp.conv[0], pp.st);
        }
    }
    if (!ov && use_cb) {
        I8CbPipe& cp = i8_cb_pipe();
        const bool cb_pipe = cp.ok && sc.i8_w2 && sc.i8_w_scale2;
        const auto launch_gu = [&](int i) {
            const int sl = i & 1;
            const int f0 = (int) ((int64_t) i * kStrip);
            const int strip = strip_of(i);
            launch_stq_weights_to_i8(gate, f0, strip, gb[sl], gs[sl], cp.st);
            cudaEventRecord(cp.conv[sl], cp.st);
            launch_stq_weights_to_i8(up, f0, strip, ub[sl], us[sl], cp.st2);
            cudaEventRecord(cp.conv2[sl], cp.st2);
        };
        if (cb_pipe) {
            cudaEventRecord(cp.sync, st);
            cudaStreamWaitEvent(cp.st, cp.sync, 0);
            cudaStreamWaitEvent(cp.st2, cp.sync, 0);
            if (nS > 0) launch_gu(0);
        }
        for (int i = 0; i < nS; ++i) {
            const int f0 = (int) ((int64_t) i * kStrip);
            const int strip = strip_of(i);
            const int slot = i & 1;
            p2.mark(st);
            if (cb_pipe) {
                cudaStreamWaitEvent(st, cp.conv[slot], 0);
                cudaStreamWaitEvent(st, cp.conv2[slot], 0);
            } else {
                launch_stq_weights_to_i8(gate, f0, strip, gb[slot], gs[slot], st);
                launch_stq_weights_to_i8(up, f0, strip, ub[slot], us[slot], st);
            }
            p2.mark(st);
            float* ug = sc.u_gu;
            float* uu = sc.u_gu + (size_t) M * (size_t) strip;
            bool cb_ok = i8_cublas_gemm_raw(gb[slot], strip, K, hi8, M, reinterpret_cast<int32_t*>(ug), st) &&
                         i8_cublas_gemm_raw(ub[slot], strip, K, hi8 + (size_t) M * (size_t) K, M,
                                            reinterpret_cast<int32_t*>(uu), st);
            if (cb_pipe) cudaEventRecord(cp.done[slot], st);
            if (!cb_ok) {
                const basalt::prefill::i8::Segment sg{gb[slot], strip, ug, strip, gs[slot]};
                basalt::prefill::i8::gemm_segmented(&sg, 1, (int64_t) K, hi8, M,
                                                    basalt::prefill::i8::Epilogue::Store, st, nullptr, 0, scale0);
                const basalt::prefill::i8::Segment su{ub[slot], strip, uu, strip, us[slot]};
                basalt::prefill::i8::gemm_segmented(&su, 1, (int64_t) K, hi8 + (size_t) M * (size_t) K, M,
                                                    basalt::prefill::i8::Epilogue::Store, st, nullptr, 0, scale1);
            }
            p2.mark(st);
            bk::launch_pdl(stq_prompt_swiglu_strip_i8_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                           0, st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_f16,
                           cb_ok ? reinterpret_cast<const int32_t*>(ug) : nullptr,
                           cb_ok ? reinterpret_cast<const int32_t*>(uu) : nullptr, cb_ok ? gs[slot] : nullptr,
                           cb_ok ? us[slot] : nullptr, cb_ok ? scale0 : nullptr, cb_ok ? scale1 : nullptr);
            p2.mark(st);
            if (cb_pipe && i + 1 < nS) {
                const int ns = (i + 1) & 1;
                if (i >= 1) {
                    cudaStreamWaitEvent(cp.st, cp.done[ns], 0);
                    cudaStreamWaitEvent(cp.st2, cp.done[ns], 0);
                }
                launch_gu(i + 1);
            }
            check_cuda("stq_prompt_swiglu_strip_i8");
        }
        if (p2.on) {
            float in_ms = p2.ms(0, 1), conv_ms = 0.f, gemm_ms = 0.f, sw_ms = 0.f;
            for (int i = 0; i < nS; ++i) {
                const int b = 2 + 4 * i;
                conv_ms += p2.ms(b, b + 1);
                gemm_ms += p2.ms(b + 1, b + 2);
                sw_ms += p2.ms(b + 2, b + 3);
            }
            fprintf(stderr, "[i8prof-swi] M=%d K=%d F=%d nS=%d in=%.1f conv=%.1f gemm=%.1f swiglu=%.1f ms\n", M, K, F,
                    nS, in_ms, conv_ms, gemm_ms, sw_ms);
        }
        return;
    }
    for (int i = 0; i < nS; ++i) {
        const int f0 = (int) ((int64_t) i * kStrip);
        const int strip = strip_of(i);
        const int slot = ov ? (i & 1) : 0;
        p2.mark(st);
        if (ov) {
            if (i + 1 < nS) {
                const int ns = (i + 1) & 1;
                if (i >= 1) cudaStreamWaitEvent(pp.st, pp.gemm[ns], 0);
                launch_stq_weights_to_i8(gate, (int) ((int64_t) (i + 1) * kStrip), strip_of(i + 1), gb[ns], gs[ns], pp.st);
                launch_stq_weights_to_i8(up, (int) ((int64_t) (i + 1) * kStrip), strip_of(i + 1), ub[ns], us[ns], pp.st);
                cudaEventRecord(pp.conv[ns], pp.st);
            }
            cudaStreamWaitEvent(st, pp.conv[i & 1], 0);
        } else {
            // gate and up are independent trellis blobs: convert both at once (one on the side stream) so the
            // conversion uses 2x the SMs (each kernel is only strip/64 = 32 blocks)
            if (pp.st) {
                cudaEventRecord(pp.gemm[1], st);
                cudaStreamWaitEvent(pp.st, pp.gemm[1], 0);
                launch_stq_weights_to_i8(gate, f0, strip, gb[0], gs[0], pp.st);
                cudaEventRecord(pp.conv[0], pp.st);
                launch_stq_weights_to_i8(up, f0, strip, ub[0], us[0], st);
                cudaStreamWaitEvent(st, pp.conv[0], 0);
            } else {
                launch_stq_weights_to_i8(gate, f0, strip, gb[0], gs[0], st);
                launch_stq_weights_to_i8(up, f0, strip, ub[0], us[0], st);
            }
        }
        p2.mark(st);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        bool cb_ok = false;
        if (use_cb) {
            cb_ok = i8_cublas_gemm_raw(gb[slot], strip, K, hi8, M, reinterpret_cast<int32_t*>(ug), st) &&
                    i8_cublas_gemm_raw(ub[slot], strip, K, hi8 + (size_t) M * (size_t) K, M,
                                       reinterpret_cast<int32_t*>(uu), st);
        }
        if (!cb_ok) {
            const basalt::prefill::i8::Segment sg{gb[slot], strip, ug, strip, gs[slot]};
            basalt::prefill::i8::gemm_segmented(&sg, 1, (int64_t) K, hi8, M, basalt::prefill::i8::Epilogue::Store, st,
                                                nullptr, 0, scale0);
            const basalt::prefill::i8::Segment su{ub[slot], strip, uu, strip, us[slot]};
            basalt::prefill::i8::gemm_segmented(&su, 1, (int64_t) K, hi8 + (size_t) M * (size_t) K, M,
                                                basalt::prefill::i8::Epilogue::Store, st, nullptr, 0, scale1);
        }
        p2.mark(st);
        bk::launch_pdl(stq_prompt_swiglu_strip_i8_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_f16,
                       cb_ok ? reinterpret_cast<const int32_t*>(ug) : nullptr,
                       cb_ok ? reinterpret_cast<const int32_t*>(uu) : nullptr,
                       cb_ok ? gs[slot] : nullptr, cb_ok ? us[slot] : nullptr,
                       cb_ok ? scale0 : nullptr, cb_ok ? scale1 : nullptr);
        p2.mark(st);
        if (ov) cudaEventRecord(pp.gemm[slot], st);
        check_cuda("stq_prompt_swiglu_strip_i8");
    }
    if (p2.on) {
        float in_ms = p2.ms(0, 1), conv_ms = 0.f, gemm_ms = 0.f, sw_ms = 0.f;
        for (int i = 0; i < nS; ++i) {
            const int b = 2 + 4 * i;
            conv_ms += p2.ms(b, b + 1);
            gemm_ms += p2.ms(b + 1, b + 2);
            sw_ms += p2.ms(b + 2, b + 3);
        }
        fprintf(stderr, "[i8prof-swi] M=%d K=%d F=%d nS=%d in=%.1f conv=%.1f gemm=%.1f swiglu=%.1f ms\n", M, K, F,
                nS, in_ms, conv_ms, gemm_ms, sw_ms);
    }
}

void run_stq_i8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                    cudaStream_t st) {
    __half* down_f16 = reinterpret_cast<__half*>(sc.hi_down);
    run_stq_i8_swiglu(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr, down.suh, down_f16, sc, st);
    I8Prof2& p3 = i8_prof2();
    p3.begin();
    p3.mark(st);
    const int64_t F = down.K;
    // The gate/up int8 codes are dead after the strips: the down projection's int8 activation plane reuses hi_in.
    void* plane = reinterpret_cast<void*>(sc.hi_in);
    basalt::prefill::i8::quantize(down_f16, basalt::prefill::i8::In::F16, M, F, F, plane, st);
    check_cuda("stq_i8_down_quantize");
    const float* a_scales = basalt::prefill::i8::plane_scales(plane, M, F);
    p3.mark(st);
    bool cb_done = false;
    I8CbPipe& cp = i8_cb_pipe();
    if (sc.u_gu && i8_cublas_handle() && cp.ok && sc.i8_w2 && sc.i8_w_scale2) {
        const int64_t kStrip = StqPromptScratch::kStripRows;
        const int nS = (int) ((down.rows + kStrip - 1) / kStrip);
        int8_t* wb[2] = {sc.i8_w, sc.i8_w2};
        float* sb[2] = {sc.i8_w_scale, sc.i8_w_scale2};
        const auto strip_of = [&](int i) { return (int) std::min<int64_t>(kStrip, down.rows - (int64_t) i * kStrip); };
        const auto launch_down = [&](int i) {
            const int sl = i & 1;
            launch_stq_weights_to_i8(down, (int) ((int64_t) i * kStrip), strip_of(i), wb[sl], sb[sl], cp.st);
            cudaEventRecord(cp.conv[sl], cp.st);
        };
        cudaEventRecord(cp.sync, st);
        cudaStreamWaitEvent(cp.st, cp.sync, 0);
        if (nS > 0) launch_down(0);
        bool ok = true;
        for (int i = 0; i < nS && ok; ++i) {
            const int sl = i & 1;
            const int r0 = (int) ((int64_t) i * kStrip);
            const int strip = strip_of(i);
            cudaStreamWaitEvent(st, cp.conv[sl], 0);
            p3.mark(st);
            int32_t* raw = reinterpret_cast<int32_t*>(sc.u_gu);
            if (!i8_cublas_gemm_raw(wb[sl], strip, (int) F, static_cast<const int8_t*>(plane), M, raw, st)) {
                ok = false;
                break;
            }
            cudaEventRecord(cp.done[sl], st);
            p3.mark(st);
            bk::launch_pdl(stq_prompt_out_i8_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                           0, st, raw, sb[sl], a_scales, y, ld_y, down.svh, r0, strip);
            p3.mark(st);
            if (i + 1 < nS) {
                const int ns = (i + 1) & 1;
                if (i >= 1) cudaStreamWaitEvent(cp.st, cp.done[ns], 0);
                launch_down(i + 1);
            }
        }
        if (!ok) cudaStreamSynchronize(cp.st);
        cb_done = ok;
    }
    if (p3.on) {
        const int nst = cb_done ? (int) ((down.rows + StqPromptScratch::kStripRows - 1) / StqPromptScratch::kStripRows) : 0;
        float dq = p3.ms(0, 1), cv = 0.f, gm = 0.f, ot = 0.f;
        for (int i = 0; i < nst; ++i) {
            const int b = 2 + 3 * i;
            cv += p3.ms(b - 1, b);
            gm += p3.ms(b, b + 1);
            ot += p3.ms(b + 1, b + 2);
        }
        fprintf(stderr, "[i8prof-down] M=%d rows=%d K=%d quant=%.1f conv=%.1f gemm=%.1f out=%.1f cb=%d ms\n", M,
                (int) down.rows, (int) F, dq, cv, gm, ot, (int) cb_done);
    }
    if (!cb_done) {
        stq_i8_gemm_run(down, static_cast<const int8_t*>(plane), a_scales, y, ld_y, M, sc.i8_w, sc.i8_w_scale,
                        sc.i8_w2, sc.i8_w_scale2, st);
        bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad),
                       0, st, y, down.svh, ld_y);
    }
    check_cuda("stq_prompt_i8_down_out");
}

}  // namespace

StqPromptMode stq_prompt_mode() {
    return static_cast<StqPromptMode>(g_prompt_mode.load(std::memory_order_acquire));
}

void stq_set_prompt_mode(StqPromptMode mode) { g_prompt_mode.store((int) mode, std::memory_order_release); }

int stq_prompt_f16acc_level() {
    static const int level = [] {
        const char* e = std::getenv("BASALT_STQ_PROMPT");
        if (!e || !*e) return 0;
        const std::string s(e);
        if (s.find("f16acc-mlp") != std::string::npos || s.find("f16mlp") != std::string::npos) return 1;
        if (s.find("f16acc") != std::string::npos) return 2;
        return 0;
    }();
    return level;
}

// FP8 (E4M3) level for the Fp16 prompt path (BASALT_STQ_PROMPT): 0 = off, 1 = MLP only ("fp8-mlp"), 2 = attention
// + MLP ("fp8"). A "w" suffix ("fp8w", "fp8w-mlp") selects the CTA pre-decode variant (see stq_prompt_fp8_smem()).
// Checked before f16acc so the two families never overlap.
int stq_prompt_fp8_level() {
    static const int level = [] {
        const char* e = std::getenv("BASALT_STQ_PROMPT");
        if (!e || !*e) return 0;
        const std::string s(e);
        if (s.find("fp8-mlp") != std::string::npos) return 1;
        if (s.find("fp8") != std::string::npos) return 2;
        return 0;
    }();
    return level;
}

bool stq_prompt_fp8_smem() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_STQ_PROMPT");
        return e && std::string(e).find("fp8w") != std::string::npos;
    }();
    return on;
}

// INT8 (W8A8) prompt path ("BASALT_STQ_PROMPT=i8"): STQ trellis decoded once per chunk strip to int8 rows and the
// Hadamard-rotated activations rounded to int8 rows, the product on the int8 tensor cores (prefill::i8).
bool stq_prompt_i8_level() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_STQ_PROMPT");
        return e && std::string(e).find("i8") != std::string::npos;
    }();
    return on;
}

void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_rms_norm_f32: width outside 1..8192");
    bk::launch_pdl(stq_rms_norm_f32_kernel, dim3((unsigned) rows), dim3(kNormThreads), 0,
                   static_cast<cudaStream_t>(stream), x, w, eps, width, out);
    check_cuda("stq_rms_norm_f32");
}

void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(m, M, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const StqPromptMode mode = stq_prompt_mode();
    if (mode == StqPromptMode::Mxfp8All) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    if (mode == StqPromptMode::Fp16 && stq_prompt_i8_level() && sc.i8_w) {
        run_stq_i8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) throw std::invalid_argument("stq_prompt_gemm: K exceeds scratch");
    __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    if (mode == StqPromptMode::Fp16 && stq_prompt_fp8_level() >= 2) {
        bk::launch_pdl(stq_prompt_in_fp8_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x,
                       x_bf16, m.suh, m.suh, reinterpret_cast<uint8_t*>(hi), inv, (int) m.K, M);
        check_cuda("stq_prompt_in_fp8");
        launch_prompt_gemm_fp8_sel(make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows), st);
    } else {
        bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x,
                       x_bf16, m.suh, m.suh, hi, inv, (int) m.K, M);
        check_cuda("stq_prompt_in");
        const PromptGemmArgs args = make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows);
        if (mode == StqPromptMode::Hybrid) launch_prompt_gemm_t<true>(args, st);
        else launch_prompt_gemm_acc(args, st, stq_prompt_f16acc_level() >= 2);
    }
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   m.svh, ld_y);
    check_cuda("stq_prompt_out_inplace");
}

void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || gate.K > sc.max_e)
        throw std::invalid_argument("stq_prompt_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_swiglu(gate, up, x, x_bf16, y_f32, act_h, M, sc, st);
        return;
    }
    if (stq_prompt_i8_level() && sc.i8_w) {
        run_stq_i8_swiglu(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, sc, st);
        return;
    }
    if (stq_prompt_fp8_level() >= 1) {
        run_swiglu_strips_fp8(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st);
        return;
    }
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st);
}

void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        throw std::invalid_argument("stq_prompt_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, nullptr, 0.f, y, ld_y, M, sc, st);
        return;
    }
    if (stq_prompt_i8_level() && sc.i8_w) {
        run_stq_i8_mlp(gate, up, down, x, x_bf16, nullptr, 0.f, y, ld_y, M, sc, st);
        return;
    }
    if (stq_prompt_fp8_level() >= 1) {
        run_swiglu_strips_fp8(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh,
                              reinterpret_cast<uint8_t*>(sc.hi_down), sc.inv_down, sc, st);
        launch_prompt_gemm_fp8_sel(make_prompt_args(down, nullptr, reinterpret_cast<__half*>(sc.hi_down), sc.inv_down, y,
                                                ld_y, M, 0, (int) down.rows),
                               st);
    } else {
        __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
        run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh, hi_down,
                               sc.inv_down, sc, st);
        launch_prompt_gemm_acc(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows),
                               st, stq_prompt_f16acc_level() >= 1);
    }
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_down_out");
}

void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f ||
        gate.K > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_prompt_norm_mlp: shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, false, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    if (stq_prompt_i8_level() && sc.i8_w) {
        run_stq_i8_mlp(gate, up, down, x, false, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    if (stq_prompt_fp8_level() >= 1) {
        run_swiglu_strips_fp8(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh,
                              reinterpret_cast<uint8_t*>(sc.hi_down), sc.inv_down, sc, st);
        launch_prompt_gemm_fp8_sel(make_prompt_args(down, nullptr, reinterpret_cast<__half*>(sc.hi_down), sc.inv_down, y,
                                                ld_y, M, 0, (int) down.rows),
                               st);
    } else {
        __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
        run_swiglu_strips_fp16(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down,
                               sc, st);
        launch_prompt_gemm_acc(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows),
                               st, stq_prompt_f16acc_level() >= 1);
    }
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_norm_down_out");
}

}  // namespace basalt::models::museglimmer
