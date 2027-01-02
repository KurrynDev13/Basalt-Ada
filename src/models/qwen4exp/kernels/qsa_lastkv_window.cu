// src/models/qwen4exp/kernels/qsa_lastkv_window.cu - multi-row (verify / batch-window) LastKV attention.
//
// The per-row math of qsa_lastkv.cu (xhdual query pre-transform, two-zone joint softmax, pre-gate mv_hi + bounded
// dyno combine) split over `n_q` rows: project_q -> attn_window -> combine_window.  Each row carries its own
// absolute position and selection width in `steps` and its own selection in `ids + row * cap`; the zone split adds
// the batch-window clamp (`donor_after_consumer`: ids >= the segment's first row's position stay own-zone, since the
// donor layer has not appended this window's tokens yet).  The single-session form uses one own/donor pool pair for
// every row; the segment form reads each row's own pools from its slot in the segment table and its donor pools
// from `donor_slots[slot]`.  fp32 math, fp16 pools only.
//
// Each block is one (row, head); the 8 warps split the selected ids and keep per-warp online-softmax state, so the
// per-id loop has no block barrier at all.  Pool rows are read 16 B (8 fp16) per lane, fully coalesced; the warp
// partials merge once through shared memory.  project_q reads the projection rows coalesced per warp and combine
// splits mv_hi / dyno_w2 over the warps with float4 loads.
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kGroup = kHeads / kKvHeads;
constexpr int kDim = 256;
constexpr int kHalfR = 32;
constexpr int kRot = 64;
constexpr int kNope = kDim - kRot;
constexpr int kDynRank = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

bool check_geometry(const QsaShapes& s, const char* who) {
    if (s.n_head == kHeads && s.n_head_kv == kKvHeads && s.head_dim == kDim && s.n_rot == kRot && s.page_size >= 1)
        return true;
    basalt::log::error("basalt",
                       "qsa_lastkv_window: %s: unsupported geometry (need n_head 16, n_head_kv 2, head_dim 256, "
                       "n_rot 64, page_size >= 1)",
                       who);
    return false;
}

bool pools_usable(const QsaAttnPools& p) {
    return p.k_pool != nullptr && p.v_pool != nullptr && p.page_table != nullptr;
}

bool check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_lastkv_window: %s launch: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Block-wide fp32 sum; every thread must call it with `red` pointing at kWarps floats.
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < kWarps ? red[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void load8_f32(const float* __restrict__ p, float* out) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__device__ __forceinline__ void load8_f16(const uint16_t* __restrict__ p, float* out) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// ================= 1. xhdual query pre-transform over (row pair, head) =================
// Two rows of the same head share every weight load: warp w owns output rows o = warp, warp+8, ..., each lane
// reads its 6 of the 192 inputs (a contiguous 32-float run) and applies them to both rows' queries.
// dynq's w1/w3 are coalesced over the 128 rank lanes; w2 is a shared float4 load for both rows.
__global__ void __launch_bounds__(kThreads)
project_q_window_kernel(const float* __restrict__ qcur, LastkvLayerWeights w, float* __restrict__ q_hi0,
                        float* __restrict__ q_hi1, int64_t n_q) {
    const int head = blockIdx.x;
    const int row0 = blockIdx.y * 2;
    const int row1 = row0 + 1;
    const bool have1 = row1 < n_q;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = head / kGroup;
    const size_t base0 = ((size_t) row0 * kHeads + head) * kDim;
    const size_t base1 = base0 + (size_t) kHeads * kDim;
    const float* qh0 = qcur + base0;
    const float* qh1 = qcur + base1;

    __shared__ float s_proj[2][2 * kNope];
    __shared__ float s_prod[2][kDynRank];
    __shared__ float s_red[kWarps];
    __shared__ float s_qn[2][kNope];

    if (tid < kNope) {
        s_qn[0][tid] = qh0[kRot + tid];
        s_qn[1][tid] = have1 ? qh1[kRot + tid] : 0.f;
    }
    float qn0[6], qn1[6];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        qn0[s] = __ldg(qh0 + kRot + s * 32 + lane);
        qn1[s] = have1 ? __ldg(qh1 + kRot + s * 32 + lane) : 0.f;
    }

#pragma unroll 2
    for (int o = warp; o < 2 * kNope; o += kWarps) {
        const float* wrow = w.mk_nope_hi + (size_t) o * (2 * kNope) + (size_t) grp * kNope;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int s = 0; s < 6; ++s) {
            const float wv = __ldg(wrow + s * 32 + lane);
            a0 = fmaf(qn0[s], wv, a0);
            a1 = fmaf(qn1[s], wv, a1);
        }
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        if (lane == 0) {
            s_proj[0][o] = a0;
            s_proj[1][o] = a1;
        }
    }
    __syncthreads();

    const bool has_dynq = w.dynq_w1 != nullptr && w.dynq_w2 != nullptr && w.dynq_w3 != nullptr;
    if (has_dynq) {
        float ss0 = tid < kNope ? s_qn[0][tid] * s_qn[0][tid] : 0.f;
        float ss1 = tid < kNope ? s_qn[1][tid] * s_qn[1][tid] : 0.f;
        const float rms_qn0 = sqrtf(block_sum(ss0, s_red) / (float) kNope + 1e-6f);
        const float rms_qn1 = sqrtf(block_sum(ss1, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            const float inv0 = 1.f / rms_qn0;
            const float inv1 = 1.f / rms_qn1;
            float a10 = 0.f, a30 = 0.f, a11 = 0.f, a31 = 0.f;
            for (int din = 0; din < kNope; ++din) {
                const size_t wb = ((size_t) head * kNope + din) * kDynRank + tid;
                const float w1v = __ldg(w.dynq_w1 + wb);
                const float w3v = __ldg(w.dynq_w3 + wb);
                const float q0d = s_qn[0][din] * inv0;
                const float q1d = s_qn[1][din] * inv1;
                a10 = fmaf(q0d, w1v, a10);
                a30 = fmaf(q0d, w3v, a30);
                a11 = fmaf(q1d, w1v, a11);
                a31 = fmaf(q1d, w3v, a31);
            }
            s_prod[0][tid] = silu(a10) * a30;
            s_prod[1][tid] = silu(a11) * a31;
        }
        __syncthreads();
        float sp0 = 0.f, sp1 = 0.f;
        for (int o = tid; o < 2 * kNope; o += kThreads) {
            sp0 += s_proj[0][o] * s_proj[0][o];
            sp1 += s_proj[1][o] * s_proj[1][o];
        }
        const float rms_p0 = sqrtf(block_sum(sp0, s_red) / (float) (2 * kNope) + 1e-6f);
        const float rms_p1 = sqrtf(block_sum(sp1, s_red) / (float) (2 * kNope) + 1e-6f);
        if (tid < (2 * kNope) / 4) {
            const int q0 = tid * 4;
            float d0[4] = {}, d1[4] = {};
            for (int r = 0; r < kDynRank; ++r) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(
                    w.dynq_w2 + ((size_t) head * kDynRank + r) * (2 * kNope) + q0));
                const float pr0 = s_prod[0][r];
                const float pr1 = s_prod[1][r];
                d0[0] = fmaf(pr0, wv.x, d0[0]); d0[1] = fmaf(pr0, wv.y, d0[1]);
                d0[2] = fmaf(pr0, wv.z, d0[2]); d0[3] = fmaf(pr0, wv.w, d0[3]);
                d1[0] = fmaf(pr1, wv.x, d1[0]); d1[1] = fmaf(pr1, wv.y, d1[1]);
                d1[2] = fmaf(pr1, wv.z, d1[2]); d1[3] = fmaf(pr1, wv.w, d1[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_proj[0][q0 + i] += tanhf(d0[i]) * rms_p0;
                s_proj[1][q0 + i] += tanhf(d1[i]) * rms_p1;
            }
        }
        __syncthreads();
    }

    if (tid < kHalfR) {
        const float a0v = qh0[tid], a1v = qh0[kHalfR + tid];
        const float b0v = have1 ? qh1[tid] : 0.f, b1v = have1 ? qh1[kHalfR + tid] : 0.f;
        for (int t = 0; t < 2; ++t) {
            const size_t ao = ((size_t) t * kKvHeads + grp) * kHalfR + tid;
            const float a = w.mk_rope_a_hi[ao];
            const float b = w.mk_rope_b_hi[ao];
            float* dst0 = (t == 0 ? q_hi0 : q_hi1) + base0;
            dst0[tid] = a * a0v + b * a1v;
            dst0[kHalfR + tid] = -b * a0v + a * a1v;
            if (have1) {
                float* dst1 = (t == 0 ? q_hi0 : q_hi1) + base1;
                dst1[tid] = a * b0v + b * b1v;
                dst1[kHalfR + tid] = -b * b0v + a * b1v;
            }
        }
    }
    for (int o = tid; o < kNope; o += kThreads) {
        q_hi0[base0 + kRot + o] = s_proj[0][o];
        q_hi1[base0 + kRot + o] = s_proj[0][kNope + o];
        if (have1) {
            q_hi0[base1 + kRot + o] = s_proj[1][o];
            q_hi1[base1 + kRot + o] = s_proj[1][kNope + o];
        }
    }
}

// ================= 2. two-zone joint-softmax attention over rows =================

struct WindowAttnArgs {
    const float* qcur;
    const float* q_hi0;
    const float* q_hi1;
    QsaAttnPools own;      ///< uniform own pools when !SEG
    QsaAttnPools donor;    ///< uniform donor pools when !SEG
    QsaSegTable tab;       ///< rows/slots when SEG
    const QsaAttnPools* donor_slots;   ///< SEG: per-slot donor pools
    const int32_t* ids;    ///< [n_q, cap]
    const int32_t* steps;  ///< [n_q, kStepCount]
    int64_t cap;
    int64_t chunk_size;
    int64_t sink_tokens;
    bool donor_after_consumer;
    int32_t page_size;
    float* out_own;
    float* out_h0;
    float* out_h1;
};

template <bool SEG>
__global__ void __launch_bounds__(kThreads)
attn_window_kernel(WindowAttnArgs a) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kvh = head / kGroup;
    const int ps = a.page_size;
    const float scale = 1.f / sqrtf((float) kDim);
    const size_t base = ((size_t) row * kHeads + head) * kDim;

    __shared__ float s_m[kWarps], s_l[kWarps];
    __shared__ float s_own[kWarps][kDim], s_h0[kWarps][kDim], s_h1[kWarps][kDim];
    __shared__ int2 s_meta[kThreads];   // row0 (-1 invalid), row1 (-2 own zone)

    QsaAttnPools own = a.own;
    QsaAttnPools donor = a.donor;
    int first_row = 0;
    if constexpr (SEG) {
        const QsaSeg rg = a.tab.rows[row];
        if (rg.slot < 0) {
            a.out_own[base + tid] = 0.f;
            a.out_h0[base + tid] = 0.f;
            a.out_h1[base + tid] = 0.f;
            return;
        }
        own = a.tab.slots[rg.slot].pools();
        donor = a.donor_slots[rg.slot];
        first_row = rg.first;
    }

    const int32_t* steps = a.steps + (size_t) row * kStepCount;
    const int width = steps[kStepWidth];
    const int64_t pos = (int64_t) steps[kStepPos];
    const int64_t win_start = (int64_t) a.steps[(size_t) first_row * kStepCount + kStepPos];
    const int32_t* ids = a.ids + (size_t) row * a.cap;

    // Per-lane 8 dimensions of the three queries (16 B aligned; 8 consecutive dims = one vector pool load).
    const int d0 = lane * 8;
    float qr[8], q0r[8], q1r[8];
    load8_f32(a.qcur + base + d0, qr);
    load8_f32(a.q_hi0 + base + d0, q0r);
    load8_f32(a.q_hi1 + base + d0, q1r);

    float m = -INFINITY, l = 0.f;
    float acc_own[8] = {}, acc_h0[8] = {}, acc_h1[8] = {};
    const int64_t own_start = pos - a.chunk_size + 1;

    // Resolve a tile of ids cooperatively: the page-table lookup, zone split and integer div/mod run once for the
    // block in parallel, and each warp then streams its share of the tile without a per-id page-table dependency.
    for (int base_i = 0; base_i < width; base_i += kThreads) {
        {
            const int i = base_i + tid;
            int32_t row0 = -1, row1 = -2;
            if (i < width) {
                const int32_t id = ids[i];
                const int pg = id / ps;
                const int off = id - pg * ps;
                const bool own_zone = ((int64_t) id >= own_start) || ((int64_t) id < a.sink_tokens) ||
                                      (a.donor_after_consumer && (int64_t) id >= win_start);
                if (own_zone) {
                    const long long page = (long long) own.page_table[pg];
                    if (page >= 0) row0 = (int32_t) ((page * kKvHeads + kvh) * ps + off);
                } else {
                    const long long page = (long long) donor.page_table[pg];
                    if (page >= 0) {
                        row0 = (int32_t) ((page * kKvHeads + 0) * ps + off);
                        row1 = (int32_t) ((page * kKvHeads + 1) * ps + off);
                    }
                }
            }
            s_meta[tid] = make_int2(row0, row1);
        }
        __syncthreads();
        const int n = width - base_i < kThreads ? width - base_i : kThreads;
        for (int loc = warp; loc < n; loc += kWarps) {
            const int2 meta = s_meta[loc];
            if (meta.x < 0) continue;
            const size_t r0 = (size_t) meta.x * kDim;
            const bool own_zone = meta.y == -2;
            float kr[8], k1[8], vr[8], v1[8];
            float dot = 0.f;
            if (own_zone) {
                load8_f16(own.k_pool + r0 + d0, kr);
                load8_f16(own.v_pool + r0 + d0, vr);
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], kr[j], dot);
            } else {
                const size_t r1 = (size_t) meta.y * kDim;
                load8_f16(donor.k_pool + r0 + d0, kr);
                load8_f16(donor.k_pool + r1 + d0, k1);
                load8_f16(donor.v_pool + r0 + d0, vr);
                load8_f16(donor.v_pool + r1 + d0, v1);
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(q0r[j], kr[j], fmaf(q1r[j], k1[j], dot));
            }
            const float score = warp_sum(dot) * scale;
            const float m_new = fmaxf(m, score);
            const float alpha = (m == -INFINITY) ? 0.f : __expf(m - m_new);
            const float p = __expf(score - m_new);
            m = m_new;
            l = l * alpha + p;
            if (own_zone) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc_own[j] = acc_own[j] * alpha + p * vr[j];
                    acc_h0[j] *= alpha;
                    acc_h1[j] *= alpha;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc_own[j] *= alpha;
                    acc_h0[j] = acc_h0[j] * alpha + p * vr[j];
                    acc_h1[j] = acc_h1[j] * alpha + p * v1[j];
                }
            }
        }
        __syncthreads();
    }

    // Merge the 8 warp partials (each has its own (m, l, acc) triple) into the joint softmax.
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_own[warp][d0 + j] = acc_own[j];
        s_h0[warp][d0 + j] = acc_h0[j];
        s_h1[warp][d0 + j] = acc_h1[j];
    }
    __syncthreads();
    const int d = tid;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) M = fmaxf(M, s_m[w]);
    float wg[kWarps];
    float ltot = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        wg[w] = (s_m[w] == -INFINITY) ? 0.f : __expf(s_m[w] - M);
        ltot += wg[w] * s_l[w];
    }
    const float inv = ltot > 0.f ? 1.f / ltot : 0.f;
    float oo = 0.f, oh0 = 0.f, oh1 = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        oo += wg[w] * s_own[w][d];
        oh0 += wg[w] * s_h0[w][d];
        oh1 += wg[w] * s_h1[w][d];
    }
    a.out_own[base + d] = oo * inv;
    a.out_h0[base + d] = oh0 * inv;
    a.out_h1[base + d] = oh1 * inv;
}

// ================= 3. output combine (pre-gate) over (row pair, head) =================
// Two rows of the same head share every weight read.  mv_hi and dyno_w2 are split over the 8 warps (each warp
// sums 1/8 of k/r and owns two float4 dims per lane), then the warp partials reduce through shared memory.
__global__ void __launch_bounds__(kThreads)
combine_window_kernel(const float* __restrict__ out_own, const float* __restrict__ out_h0,
                      const float* __restrict__ out_h1, const float* __restrict__ qcur, LastkvLayerWeights w,
                      float* __restrict__ out, int64_t n_q) {
    const int head = blockIdx.x;
    const int row0 = blockIdx.y * 2;
    const int row1 = row0 + 1;
    const bool have1 = row1 < n_q;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = head / kGroup;
    const size_t base0 = ((size_t) row0 * kHeads + head) * kDim;
    const size_t base1 = base0 + (size_t) kHeads * kDim;

    __shared__ float s_oh[2][2 * kDim];
    __shared__ float s_qn[2][kNope];
    __shared__ float s_prod[2][kDynRank];
    __shared__ float s_red[kWarps];
    __shared__ float s_part[2][kWarps][kDim];

    if (tid < kDim) {
        s_oh[0][tid] = out_h0[base0 + tid];
        s_oh[0][kDim + tid] = out_h1[base0 + tid];
        s_oh[1][tid] = have1 ? out_h0[base1 + tid] : 0.f;
        s_oh[1][kDim + tid] = have1 ? out_h1[base1 + tid] : 0.f;
    }
    if (tid < kNope) {
        s_qn[0][tid] = qcur[base0 + kRot + tid];
        s_qn[1][tid] = have1 ? qcur[base1 + kRot + tid] : 0.f;
    }
    __syncthreads();

    const bool has_dyno = w.dyno_w1 != nullptr && w.dyno_wq != nullptr && w.dyno_w2 != nullptr;
    if (has_dyno) {
        float ss0 = 0.f, ss1 = 0.f;
        for (int d = tid; d < 2 * kDim; d += kThreads) {
            ss0 += s_oh[0][d] * s_oh[0][d];
            ss1 += s_oh[1][d] * s_oh[1][d];
        }
        const float rms_oh0 = sqrtf(block_sum(ss0, s_red) / (float) (2 * kDim) + 1e-6f);
        const float rms_oh1 = sqrtf(block_sum(ss1, s_red) / (float) (2 * kDim) + 1e-6f);
        const float sq0 = tid < kNope ? s_qn[0][tid] * s_qn[0][tid] : 0.f;
        const float sq1 = tid < kNope ? s_qn[1][tid] * s_qn[1][tid] : 0.f;
        const float rms_qn0 = sqrtf(block_sum(sq0, s_red) / (float) kNope + 1e-6f);
        const float rms_qn1 = sqrtf(block_sum(sq1, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            const float* p1 = w.dyno_w1 + (size_t) head * (2 * kDim) * kDynRank + tid;
            const float* pq = w.dyno_wq + (size_t) head * kNope * kDynRank + tid;
            float a10 = 0.f, a11 = 0.f, aq0 = 0.f, aq1 = 0.f;
            for (int d = 0; d < 2 * kDim; d += 4) {
                const float c0 = p1[(size_t) (d + 0) * kDynRank];
                const float c1 = p1[(size_t) (d + 1) * kDynRank];
                const float c2 = p1[(size_t) (d + 2) * kDynRank];
                const float c3 = p1[(size_t) (d + 3) * kDynRank];
                a10 += s_oh[0][d + 0] * c0; a10 += s_oh[0][d + 1] * c1;
                a10 += s_oh[0][d + 2] * c2; a10 += s_oh[0][d + 3] * c3;
                a11 += s_oh[1][d + 0] * c0; a11 += s_oh[1][d + 1] * c1;
                a11 += s_oh[1][d + 2] * c2; a11 += s_oh[1][d + 3] * c3;
            }
            for (int d = 0; d < kNope; d += 4) {
                const float c0 = pq[(size_t) (d + 0) * kDynRank];
                const float c1 = pq[(size_t) (d + 1) * kDynRank];
                const float c2 = pq[(size_t) (d + 2) * kDynRank];
                const float c3 = pq[(size_t) (d + 3) * kDynRank];
                aq0 += s_qn[0][d + 0] * c0; aq0 += s_qn[0][d + 1] * c1;
                aq0 += s_qn[0][d + 2] * c2; aq0 += s_qn[0][d + 3] * c3;
                aq1 += s_qn[1][d + 0] * c0; aq1 += s_qn[1][d + 1] * c1;
                aq1 += s_qn[1][d + 2] * c2; aq1 += s_qn[1][d + 3] * c3;
            }
            s_prod[0][tid] = silu(a10 / rms_oh0) * (aq0 / rms_qn0);
            s_prod[1][tid] = silu(a11 / rms_oh1) * (aq1 / rms_qn1);
        }
        __syncthreads();
    }

    // o_lin[tid] = sum_k s_oh[k] * mv_hi[k, grp*256 + tid], for both rows
    const float* mv = w.mv_hi + (size_t) grp * kDim;
    float r0l[4] = {}, r0h[4] = {}, r1l[4] = {}, r1h[4] = {};
    for (int k = warp; k < 2 * kDim; k += kWarps) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(mv + (size_t) k * (2 * kDim) + lane * 4));
        const float4 b = __ldg(reinterpret_cast<const float4*>(mv + (size_t) k * (2 * kDim) + 128 + lane * 4));
        const float oh0 = s_oh[0][k], oh1 = s_oh[1][k];
        r0l[0] = fmaf(oh0, a.x, r0l[0]); r0l[1] = fmaf(oh0, a.y, r0l[1]);
        r0l[2] = fmaf(oh0, a.z, r0l[2]); r0l[3] = fmaf(oh0, a.w, r0l[3]);
        r0h[0] = fmaf(oh0, b.x, r0h[0]); r0h[1] = fmaf(oh0, b.y, r0h[1]);
        r0h[2] = fmaf(oh0, b.z, r0h[2]); r0h[3] = fmaf(oh0, b.w, r0h[3]);
        r1l[0] = fmaf(oh1, a.x, r1l[0]); r1l[1] = fmaf(oh1, a.y, r1l[1]);
        r1l[2] = fmaf(oh1, a.z, r1l[2]); r1l[3] = fmaf(oh1, a.w, r1l[3]);
        r1h[0] = fmaf(oh1, b.x, r1h[0]); r1h[1] = fmaf(oh1, b.y, r1h[1]);
        r1h[2] = fmaf(oh1, b.z, r1h[2]); r1h[3] = fmaf(oh1, b.w, r1h[3]);
    }
    *reinterpret_cast<float4*>(&s_part[0][warp][lane * 4]) = make_float4(r0l[0], r0l[1], r0l[2], r0l[3]);
    *reinterpret_cast<float4*>(&s_part[0][warp][128 + lane * 4]) = make_float4(r0h[0], r0h[1], r0h[2], r0h[3]);
    *reinterpret_cast<float4*>(&s_part[1][warp][lane * 4]) = make_float4(r1l[0], r1l[1], r1l[2], r1l[3]);
    *reinterpret_cast<float4*>(&s_part[1][warp][128 + lane * 4]) = make_float4(r1h[0], r1h[1], r1h[2], r1h[3]);
    __syncthreads();
    float olin0 = 0.f, olin1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < kWarps; ++ww) {
        olin0 += s_part[0][ww][tid];
        olin1 += s_part[1][ww][tid];
    }
    float val0 = out_own[base0 + tid] + olin0;
    float val1 = have1 ? out_own[base1 + tid] + olin1 : 0.f;
    if (has_dyno) {
        const float ol_rms0 = sqrtf(block_sum(olin0 * olin0, s_red) / (float) kDim + 1e-6f);
        const float ol_rms1 = sqrtf(block_sum(olin1 * olin1, s_red) / (float) kDim + 1e-6f);
        float d0l[4] = {}, d0h[4] = {}, d1l[4] = {}, d1h[4] = {};
        for (int r = warp; r < kDynRank; r += kWarps) {
            const float* rowp = w.dyno_w2 + ((size_t) head * kDynRank + r) * kDim;
            const float4 a = __ldg(reinterpret_cast<const float4*>(rowp + lane * 4));
            const float4 b = __ldg(reinterpret_cast<const float4*>(rowp + 128 + lane * 4));
            const float pr0 = s_prod[0][r], pr1 = s_prod[1][r];
            d0l[0] = fmaf(pr0, a.x, d0l[0]); d0l[1] = fmaf(pr0, a.y, d0l[1]);
            d0l[2] = fmaf(pr0, a.z, d0l[2]); d0l[3] = fmaf(pr0, a.w, d0l[3]);
            d0h[0] = fmaf(pr0, b.x, d0h[0]); d0h[1] = fmaf(pr0, b.y, d0h[1]);
            d0h[2] = fmaf(pr0, b.z, d0h[2]); d0h[3] = fmaf(pr0, b.w, d0h[3]);
            d1l[0] = fmaf(pr1, a.x, d1l[0]); d1l[1] = fmaf(pr1, a.y, d1l[1]);
            d1l[2] = fmaf(pr1, a.z, d1l[2]); d1l[3] = fmaf(pr1, a.w, d1l[3]);
            d1h[0] = fmaf(pr1, b.x, d1h[0]); d1h[1] = fmaf(pr1, b.y, d1h[1]);
            d1h[2] = fmaf(pr1, b.z, d1h[2]); d1h[3] = fmaf(pr1, b.w, d1h[3]);
        }
        *reinterpret_cast<float4*>(&s_part[0][warp][lane * 4]) = make_float4(d0l[0], d0l[1], d0l[2], d0l[3]);
        *reinterpret_cast<float4*>(&s_part[0][warp][128 + lane * 4]) = make_float4(d0h[0], d0h[1], d0h[2], d0h[3]);
        *reinterpret_cast<float4*>(&s_part[1][warp][lane * 4]) = make_float4(d1l[0], d1l[1], d1l[2], d1l[3]);
        *reinterpret_cast<float4*>(&s_part[1][warp][128 + lane * 4]) = make_float4(d1h[0], d1h[1], d1h[2], d1h[3]);
        __syncthreads();
        float dq0 = 0.f, dq1 = 0.f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) {
            dq0 += s_part[0][ww][tid];
            dq1 += s_part[1][ww][tid];
        }
        val0 += tanhf(dq0) * ol_rms0;
        val1 += tanhf(dq1) * ol_rms1;
    }
    out[base0 + tid] = val0;
    if (have1) out[base1 + tid] = val1;
}

bool weights_usable(const LastkvLayerWeights& w) {
    return w.mk_nope_hi != nullptr && w.mk_rope_a_hi != nullptr && w.mk_rope_b_hi != nullptr && w.mv_hi != nullptr;
}

}  // namespace

bool lastkv_window_supported() { return true; }

bool lastkv_project_q_window(const float* qcur, const LastkvLayerWeights& w, float* q_hi0, float* q_hi1, int64_t n_q,
                             void* stream) {
    if (n_q <= 0) return true;
    if (!qcur || !q_hi0 || !q_hi1 || !weights_usable(w)) {
        basalt::log::error("basalt", "qsa_lastkv_window: project_q: null input, output or weights");
        return false;
    }
    const dim3 grid((unsigned) kHeads, (unsigned) ((n_q + 1) / 2));
    project_q_window_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(qcur, w, q_hi0, q_hi1, n_q);
    return check_launch("project_q_window");
}

bool lastkv_attn_window(const float* qcur, const float* q_hi0, const float* q_hi1, const QsaAttnPools& own,
                        const QsaAttnPools& donor, const int32_t* ids, const int32_t* steps, int64_t cap, int64_t n_q,
                        int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer, const QsaShapes& s,
                        float* out_own, float* out_h0, float* out_h1, void* stream) {
    if (!check_geometry(s, "attn_window")) return false;
    if (n_q <= 0) return true;
    if (!qcur || !q_hi0 || !q_hi1 || !ids || !steps || !out_own || !out_h0 || !out_h1 || cap <= 0 || chunk_size < 1) {
        basalt::log::error("basalt", "qsa_lastkv_window: attn_window: null input/output or non-positive size");
        return false;
    }
    if (!pools_usable(own) || !pools_usable(donor)) {
        basalt::log::error("basalt", "qsa_lastkv_window: attn_window: own and donor pools must be fp16");
        return false;
    }
    WindowAttnArgs a{};
    a.qcur = qcur; a.q_hi0 = q_hi0; a.q_hi1 = q_hi1;
    a.own = own; a.donor = donor;
    a.ids = ids; a.steps = steps; a.cap = cap;
    a.chunk_size = chunk_size; a.sink_tokens = sink_tokens;
    a.donor_after_consumer = donor_after_consumer;
    a.page_size = (int32_t) s.page_size;
    a.out_own = out_own; a.out_h0 = out_h0; a.out_h1 = out_h1;
    const dim3 grid((unsigned) kHeads, (unsigned) n_q);
    attn_window_kernel<false><<<grid, kThreads, 0, (cudaStream_t) stream>>>(a);
    return check_launch("attn_window");
}

bool lastkv_attn_window_seg(const float* qcur, const float* q_hi0, const float* q_hi1, const QsaSegTable& t,
                            const QsaAttnPools* donor_slots, const int32_t* ids, const int32_t* steps, int64_t cap,
                            int64_t n_q, int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer,
                            const QsaShapes& s, float* out_own, float* out_h0, float* out_h1, void* stream) {
    if (!check_geometry(s, "attn_window_seg")) return false;
    if (n_q <= 0) return true;
    if (!qcur || !q_hi0 || !q_hi1 || !ids || !steps || !out_own || !out_h0 || !out_h1 || cap <= 0 || chunk_size < 1 ||
        t.rows == nullptr || t.slots == nullptr || donor_slots == nullptr || t.n_rows < (int) n_q) {
        basalt::log::error("basalt", "qsa_lastkv_window: attn_window_seg: null input/output, table or size");
        return false;
    }
    WindowAttnArgs a{};
    a.qcur = qcur; a.q_hi0 = q_hi0; a.q_hi1 = q_hi1;
    a.tab = t;
    a.donor_slots = donor_slots;
    a.ids = ids; a.steps = steps; a.cap = cap;
    a.chunk_size = chunk_size; a.sink_tokens = sink_tokens;
    a.donor_after_consumer = donor_after_consumer;
    a.page_size = (int32_t) s.page_size;
    a.out_own = out_own; a.out_h0 = out_h0; a.out_h1 = out_h1;
    const dim3 grid((unsigned) kHeads, (unsigned) n_q);
    attn_window_kernel<true><<<grid, kThreads, 0, (cudaStream_t) stream>>>(a);
    return check_launch("attn_window_seg");
}

bool lastkv_combine_window(const float* out_own, const float* out_h0, const float* out_h1, const float* qcur,
                           const LastkvLayerWeights& w, float* out, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (!out_own || !out_h0 || !out_h1 || !qcur || !out || !weights_usable(w)) {
        basalt::log::error("basalt", "qsa_lastkv_window: combine: null input, output or weights");
        return false;
    }
    const dim3 grid((unsigned) kHeads, (unsigned) ((n_q + 1) / 2));
    combine_window_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(out_own, out_h0, out_h1, qcur, w, out, n_q);
    return check_launch("combine_window");
}

}  // namespace basalt::kernels
