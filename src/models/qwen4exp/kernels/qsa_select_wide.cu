// src/models/qwen4exp/kernels/qsa_select_wide.cu - the QSA indexer's block scores for a 256-wide indexer head (Qwen4-MoE).
//
// The scores of qsa_select.cu's warp kernels (one warp per (query, block): relu of the head's dot product, summed over the
// four heads, +1e9 for a tail block that has cells), with a lane holding eight dimensions (two float4) where the 128-wide
// kernels hold four.  The tensor-core and two-pass scorers and the register kernels are built for 128 and decline this
// geometry; this is the one that runs it.  On compute capability 8.9 a decode window (up to 16 queries, every block
// launched) runs block_scores_wide_window_kernel: its queries' indexer heads staged once in shared memory and each pooled
// key block read once for all of them, on a persistent grid of two CTAs an SM; the same scores bit for bit.
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int W = 256, HEADS = 4, R = 4, WARPS = 8;

// the four heads' relu-summed dot products of a lane's eight dimensions of the key with the query rows `q` (head stride W)
__device__ __forceinline__ float score_block(const float* key, const float* q, int lane) {
    const float4 k0 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float4 k1 = *reinterpret_cast<const float4*>(key + 128 + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const float4 q0 = *reinterpret_cast<const float4*>(q + h * W + lane * 4);
        const float4 q1 = *reinterpret_cast<const float4*>(q + h * W + 128 + lane * 4);
        float d = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
        d += k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// score_block's four per-head butterflies run as one transposed butterfly: lanes 8h..8h+7 end with head h's sum, each the
// same additions in the same order as score_block's, and lane 0 adds the relus in head order. The same score, bit for bit.
__device__ __forceinline__ float heads_score_wide(float a0, float a1, float a2, float a3, int lane) {
    const bool hi = (lane & 16) != 0, b = (lane & 8) != 0;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? a0 : a2, 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? a1 : a3, 16);
    const float e0 = (hi ? a2 : a0) + r0, e1 = (hi ? a3 : a1) + r1;
    const float r2 = __shfl_xor_sync(0xffffffffu, b ? e0 : e1, 8);
    float f = (b ? e1 : e0) + r2;
    f += __shfl_xor_sync(0xffffffffu, f, 4);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    const float r = f > 0.0f ? f : 0.0f;
    const float g1 = __shfl_sync(0xffffffffu, r, 8), g2 = __shfl_sync(0xffffffffu, r, 16),
                g3 = __shfl_sync(0xffffffffu, r, 24);
    return ((r + g1) + g2) + g3;
}

// The scores of a decode window's queries, CTA (bx, by) of a persistent grid of gx CTAs a row: row by takes the queries
// [by NQ, by NQ + NQ), stages their indexer heads in shared memory `qs` once, and each warp reads a pooled key block
// once for all of them, the next block's key loaded ahead. block_scores_wide_kernel's scores, bit for bit.
template <int NQ>
__device__ __forceinline__ void scores_wide_window_stage(int bx, int by, int gx, float* qs, const float* __restrict__ pooled,
                                                         int64_t ps, const float* __restrict__ dead,
                                                         const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                                         int nq, int64_t max_blocks, float* __restrict__ out, int skip_identity) {
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    const int q0 = by * NQ;
    if (q0 >= nq) return;
    q_idx += (size_t) q0 * HEADS * W;
    steps += (size_t) q0 * kStepCount;
    out += (size_t) q0 * max_blocks;
    nq = nq - q0 < NQ ? nq - q0 : NQ;

    int64_t top = 0;
    int64_t nbid[NQ], nkv[NQ];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = qi < nq ? qi : nq - 1;
        nbid[qi] = qi < nq ? steps[qc * kStepCount + kStepNBid] : -1;
        nkv[qi] = steps[qc * kStepCount + kStepNKv];
        if (nbid[qi] > top) top = nbid[qi];
    }
    const int64_t lim = top < max_blocks - 1 ? top : max_blocks - 1;
    const int tid = (int) threadIdx.x;
    if ((int64_t) bx * WARPS > lim) return;   // the whole CTA has no block

    const int total_f4 = (nq * HEADS * W) >> 2;
    const float4* q_src = reinterpret_cast<const float4*>(q_idx);
    float4* q_dst = reinterpret_cast<float4*>(qs);
    for (int i = tid; i < total_f4; i += WARPS * 32) q_dst[i] = q_src[i];
    __syncthreads();

    const int64_t b0 = (int64_t) bx * WARPS + (tid >> 5);
    if (b0 > lim) return;
    const int lane = tid & 31;
    const int64_t wstride = (int64_t) gx * WARPS;
    const float4 kd0 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float4 kd1 = *reinterpret_cast<const float4*>(dead + 128 + lane * 4);
    float4 kp0 = *reinterpret_cast<const float4*>(pooled + b0 * ps + lane * 4);
    float4 kp1 = *reinterpret_cast<const float4*>(pooled + b0 * ps + 128 + lane * 4);
    for (int64_t b = b0; b <= lim; b += wstride) {
        const float4 cur0 = kp0, cur1 = kp1;
        if (b + wstride <= lim) {
            kp0 = *reinterpret_cast<const float4*>(pooled + (b + wstride) * ps + lane * 4);
            kp1 = *reinterpret_cast<const float4*>(pooled + (b + wstride) * ps + 128 + lane * 4);
        }
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (b > nbid[qi]) continue;
            const bool is_tail = b == nbid[qi];
            const float4 k0 = is_tail ? kd0 : cur0;
            const float4 k1 = is_tail ? kd1 : cur1;
            const float* q = qs + qi * HEADS * W;
            float dd[HEADS];
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const float4 q0v = *reinterpret_cast<const float4*>(q + h * W + lane * 4);
                const float4 q1v = *reinterpret_cast<const float4*>(q + h * W + 128 + lane * 4);
                float d = k0.x * q0v.x + k0.y * q0v.y + k0.z * q0v.z + k0.w * q0v.w;
                d += k1.x * q1v.x + k1.y * q1v.y + k1.z * q1v.z + k1.w * q1v.w;
                dd[h] = d;
            }
            float score = heads_score_wide(dd[0], dd[1], dd[2], dd[3], lane);
            if (lane == 0) {
                if (is_tail && nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

template <int NQ>
__global__ void __launch_bounds__(WARPS * 32) block_scores_wide_window_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              int skip_identity) {
    __shared__ __align__(16) float qs[NQ * HEADS * W];
    pdl_launch_dependents();
    pdl_wait();
    scores_wide_window_stage<NQ>((int) blockIdx.x, (int) blockIdx.y, (int) gridDim.x, qs, pooled, ps, dead, q_idx, steps, nq,
                                 max_blocks, out, skip_identity);
}

__global__ void __launch_bounds__(WARPS * 32) block_scores_wide_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                       const float* __restrict__ dead,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps,
                                                                       int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    float score = score_block(b == n_bid ? dead : pooled + b * ps, q_idx + qi * HEADS * W, lane);
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

// rows of different sequences: row qi reads its slot's pooled and dead keys
__global__ void __launch_bounds__(WARPS * 32) block_scores_seg_wide_kernel(QsaSegTable tab,
                                                                           const float* __restrict__ q_idx,
                                                                           const int32_t* __restrict__ steps, int nq,
                                                                           int64_t max_blocks, float* __restrict__ out) {
    const int qi = blockIdx.y;
    if (qi >= nq) return;
    const QsaSegSlot& sl = tab.slots[tab.rows[qi].slot];
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int lane = threadIdx.x & 31;
    const int64_t stride = (int64_t) gridDim.x * WARPS;
    for (int64_t b = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5); b <= n_bid && b < max_blocks; b += stride) {
        float score = score_block(b == n_bid ? sl.dead : sl.pooled + b * sl.pooled_stride, q_idx + (size_t) qi * HEADS * W, lane);
        if (lane == 0) {
            if (b == n_bid && n_kv % R != 0) score += 1e9f;
            out[(size_t) qi * max_blocks + b] = score;
        }
    }
}

// The window kernel's grid on this device: two CTAs an SM on compute capability 8.9, where it has been measured against
// block_scores_wide_kernel; -1 elsewhere, where a decode window keeps the per-query kernel.
int window_grid() {
    static std::atomic<int> grid_of[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    int gx = grid_of[dev].load(std::memory_order_acquire);
    if (gx == 0) {
        int sms = 0, major = 0, minor = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        gx = major == 8 && minor == 9 ? 2 * (sms > 0 ? sms : 64) : -1;
        grid_of[dev].store(gx, std::memory_order_release);
    }
    return gx;
}

}  // namespace

void qsa_block_scores_wide(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535) {
        basalt::log::error("basalt", "qsa_block_scores_wide: unsupported indexer geometry");
        std::exit(1);
    }
    int gx = 0;
    if (nq <= 16 && active_blocks <= 0 && (gx = window_grid()) > 0) {   // a decode window: the persistent multi-query kernel
        const dim3 g((unsigned) gx);
        if (nq == 1)
            launch_pdl(block_scores_wide_window_kernel<1>, g, dim3(WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else if (nq <= 2)
            launch_pdl(block_scores_wide_window_kernel<2>, g, dim3(WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else if (nq <= 4)
            launch_pdl(block_scores_wide_window_kernel<4>, g, dim3(WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else if (nq <= 8)
            launch_pdl(block_scores_wide_window_kernel<8>, g, dim3(WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else {
            const unsigned rows = (unsigned) ((nq + 7) / 8);
            launch_pdl(block_scores_wide_window_kernel<8>, dim3(g.x / rows > 0 ? g.x / rows : 1u, rows), dim3(WARPS * 32),
                       0, (cudaStream_t) stream, pooled, pooled_stride, dead, q_idx, steps, (int) nq, max_blocks,
                       scores, skip_identity ? 1 : 0);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_wide window: %s", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + WARPS - 1) / WARPS), (unsigned) nq);
    block_scores_wide_kernel<<<grid, WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_wide: %s", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_scores_seg_wide(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535 || t.n_rows < nq) {
        basalt::log::error("basalt", "qsa_block_scores_seg_wide: unsupported indexer geometry or row count");
        std::exit(1);
    }
    // 256 CTAs wide like the 128-wide kernel: each strides over the query's blocks
    block_scores_seg_wide_kernel<<<dim3(256, (unsigned) nq), WARPS * 32, 0, (cudaStream_t) stream>>>(t, q_idx, steps, (int) nq,
                                                                                                    max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg_wide: %s", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace basalt::kernels
