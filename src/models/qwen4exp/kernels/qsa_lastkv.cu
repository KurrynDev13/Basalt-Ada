// src/models/qwen4exp/kernels/qsa_lastkv.cu - see include/basalt/models/qwen4exp/kernels/qsa_lastkv.hpp.
//
// One block per query head, 256 threads (8 warps): attention splits the selected ids over the warps (each warp
// owns a slice of dims per lane and its own online-softmax state, merged once through shared memory), so the
// per-id loop has no block barrier and pool rows are read as coalesced 16-byte vectors.  project_q reads the
// mk_nope_hi rows coalesced per warp; combine splits mv_hi/dyno_w2 over the warps with float4 loads.
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kGroup = kHeads / kKvHeads;   // 8 query heads per KV head
constexpr int kDim = 256;
constexpr int kHalfR = 32;
constexpr int kRot = 64;
constexpr int kNope = kDim - kRot;          // 192
constexpr int kDynRank = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;       // 8
// Decode attention has only one block per head (16 blocks), so it uses 16 warps per block to split the ids.
constexpr int kAttnThreads = 512;
constexpr int kAttnWarps = kAttnThreads / 32;

void fail(const char* what) { basalt::log::error("basalt", "qsa_lastkv: %s", what); }

/// Geometry check shared by the bool query and every entry point.  `quiet` suppresses the error log for the
/// pure `lastkv_supported` query.
bool check_geometry(const QsaShapes& s, const char* who, bool quiet = false) {
    if (s.n_head == kHeads && s.n_head_kv == kKvHeads && s.head_dim == kDim && s.n_rot == kRot &&
        s.page_size >= 1)
        return true;
    if (!quiet) {
        basalt::log::error("basalt",
                           "qsa_lastkv: %s: unsupported geometry (need n_head 16, n_head_kv 2, head_dim 256, "
                           "n_rot 64, page_size >= 1)",
                           who);
    }
    return false;
}

bool pools_usable(const QsaAttnPools& p) {
    return p.k_pool != nullptr && p.v_pool != nullptr && p.page_table != nullptr;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_lastkv: %s launch: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

/// Block-wide fp32 sum; every thread must call it with `red` pointing at kWarps floats.  The final barrier
/// lets the caller reuse the buffer in the next call without an extra sync.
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

// ================= 1. xhdual query pre-transform =================
//
// Outputs q_hi0 / q_hi1 [16,256] per query head:
//   dims 0..31   (rota 0): a_t[in_group] * q0 + b_t[in_group] * q1
//   dims 32..63  (rota 1): -b_t[in_group] * q0 + a_t[in_group] * q1
//   dims 64..255 (nope):   q_nope @ mk_nope_hi[t*192 + o, in_group*192 + din]
//                          + tanh(dq) * rms(q_nope_proj) when dynq weights are present
__global__ void __launch_bounds__(kThreads)
project_q_kernel(const float* __restrict__ qcur, LastkvLayerWeights w, float* __restrict__ q_hi0,
                 float* __restrict__ q_hi1) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = head / kGroup;
    const float* qh = qcur + (size_t) head * kDim;

    __shared__ float s_proj[2 * kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_red[kWarps];
    __shared__ float s_qn[kNope];

    if (tid < kNope) s_qn[tid] = qh[kRot + tid];
    float qn[6];
#pragma unroll
    for (int s = 0; s < 6; ++s) qn[s] = __ldg(qh + kRot + s * 32 + lane);

    // mk_nope_hi: 384 output rows, each a 192-dot.  Warp w owns rows o = w, w+8, ...; lane reads its 6 of 192.
#pragma unroll 2
    for (int o = warp; o < 2 * kNope; o += kWarps) {
        const float* wrow = w.mk_nope_hi + (size_t) o * (2 * kNope) + (size_t) grp * kNope;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 6; ++s) acc += qn[s] * __ldg(wrow + s * 32 + lane);
        acc = warp_sum(acc);
        if (lane == 0) s_proj[o] = acc;
    }
    __syncthreads();

    const bool has_dynq = w.dynq_w1 != nullptr && w.dynq_w2 != nullptr && w.dynq_w3 != nullptr;
    if (has_dynq) {
        // RMS of the raw query NoPE tail (per query head).
        float ss = tid < kNope ? s_qn[tid] * s_qn[tid] : 0.f;
        const float rms_qn = sqrtf(block_sum(ss, s_red) / (float) kNope + 1e-6f);

        // h1, h3 [head, 192, 128]; s_prod[r] = silu(h1[r]) * h3[r].
        if (tid < kDynRank) {
            const float inv = 1.f / rms_qn;
            float a1 = 0.f, a3 = 0.f;
            for (int din = 0; din < kNope; ++din) {
                const float qn_d = s_qn[din] * inv;
                const size_t base = ((size_t) head * kNope + din) * kDynRank + tid;
                a1 += qn_d * __ldg(w.dynq_w1 + base);
                a3 += qn_d * __ldg(w.dynq_w3 + base);
            }
            s_prod[tid] = (a1 / (1.f + expf(-a1))) * a3;
        }
        __syncthreads();

        // RMS of the base NoPE projection (384 dims).
        float ss2 = 0.f;
        for (int o = tid; o < 2 * kNope; o += kThreads) ss2 += s_proj[o] * s_proj[o];
        const float rms_proj = sqrtf(block_sum(ss2, s_red) / (float) (2 * kNope) + 1e-6f);

        // dq = (silu(h1) * h3) @ dynq_w2[head] [128, 384]; add tanh(dq) * rms_proj.
        if (tid < (2 * kNope) / 4) {
            const int q0 = tid * 4;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int r = 0; r < kDynRank; ++r) {
                const float pr = s_prod[r];
                const float4 wv = __ldg(reinterpret_cast<const float4*>(
                    w.dynq_w2 + ((size_t) head * kDynRank + r) * (2 * kNope) + q0));
                d0 += pr * wv.x; d1 += pr * wv.y; d2 += pr * wv.z; d3 += pr * wv.w;
            }
            s_proj[q0 + 0] += tanhf(d0) * rms_proj;
            s_proj[q0 + 1] += tanhf(d1) * rms_proj;
            s_proj[q0 + 2] += tanhf(d2) * rms_proj;
            s_proj[q0 + 3] += tanhf(d3) * rms_proj;
        }
        __syncthreads();
    }

    // Partial-RoPE rotation for both targets (dims 0..63).
    if (tid < kHalfR) {
        const float q0 = qh[tid];
        const float q1 = qh[kHalfR + tid];
        for (int t = 0; t < 2; ++t) {
            const size_t ao = ((size_t) t * kKvHeads + grp) * kHalfR + tid;
            const float a = w.mk_rope_a_hi[ao];
            const float b = w.mk_rope_b_hi[ao];
            float* dst = (t == 0) ? q_hi0 : q_hi1;
            dst[(size_t) head * kDim + tid] = a * q0 + b * q1;
            dst[(size_t) head * kDim + kHalfR + tid] = -b * q0 + a * q1;
        }
    }
    // NoPE outputs.
    for (int o = tid; o < kNope; o += kThreads) {
        q_hi0[(size_t) head * kDim + kRot + o] = s_proj[o];
        q_hi1[(size_t) head * kDim + kRot + o] = s_proj[kNope + o];
    }
}

// ================= 2. two-zone joint-softmax attention =================

struct AttnArgs {
    const float* qcur;
    const float* q_hi0;
    const float* q_hi1;
    QsaAttnPools own;
    QsaAttnPools donor;
    const int32_t* ids;
    const int32_t* step;
    int32_t page_size;
    int64_t chunk_size;
    int64_t sink_tokens;
    float* out_own;
    float* out_h0;
    float* out_h1;
};

__global__ void __launch_bounds__(kAttnThreads)
attn_kernel(AttnArgs a) {
    const int head = blockIdx.x;   // one block per query head
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kvh = head / kGroup;
    const int ps = a.page_size;
    const float scale = 1.f / sqrtf((float) kDim);
    const int width = __ldg(a.step + kStepWidth);
    const size_t base = (size_t) head * kDim;

    __shared__ float s_m[kAttnWarps], s_l[kAttnWarps];
    __shared__ float s_part[kAttnWarps][kDim];   // reused for out_own, out_h0, out_h1
    __shared__ int2 s_meta[kAttnThreads];        // row0 (-1 invalid), row1 (-2 own zone)

    const int d0 = lane * 8;
    float qr[8], q0r[8], q1r[8];
    load8_f32(a.qcur + base + d0, qr);
    load8_f32(a.q_hi0 + base + d0, q0r);
    load8_f32(a.q_hi1 + base + d0, q1r);

    float m = -INFINITY, l = 0.f;
    float acc_own[8] = {}, acc_h0[8] = {}, acc_h1[8] = {};
    // The zone split must follow the device step buffer: a captured single-token graph freezes host scalars.
    const int64_t own_start = (int64_t) __ldg(a.step + kStepPos) - a.chunk_size + 1;

    // Resolve a tile of ids cooperatively: the page-table lookup, zone split and integer div/mod run once for the
    // block in parallel, and each warp then streams its share of the tile without a per-id page-table dependency.
    for (int base_i = 0; base_i < width; base_i += kAttnThreads) {
        {
            const int i = base_i + tid;
            int32_t row0 = -1, row1 = -2;
            if (i < width) {
                const int32_t id = a.ids[i];
                const int pg = id / ps;
                const int off = id - pg * ps;
                const bool own_zone = ((int64_t) id >= own_start) || ((int64_t) id < a.sink_tokens);
                if (own_zone) {
                    const long long page = (long long) a.own.page_table[pg];
                    if (page >= 0) row0 = (int32_t) ((page * kKvHeads + kvh) * ps + off);
                } else {
                    const long long page = (long long) a.donor.page_table[pg];
                    if (page >= 0) {
                        row0 = (int32_t) ((page * kKvHeads + 0) * ps + off);
                        row1 = (int32_t) ((page * kKvHeads + 1) * ps + off);
                    }
                }
            }
            s_meta[tid] = make_int2(row0, row1);
        }
        __syncthreads();
        const int n = width - base_i < kAttnThreads ? width - base_i : kAttnThreads;
        for (int loc = warp; loc < n; loc += kAttnWarps) {
            const int2 meta = s_meta[loc];
            if (meta.x < 0) continue;
            const size_t r0 = (size_t) meta.x * kDim;
            const bool own_zone = meta.y == -2;
            float kr[8], k1[8], vr[8], v1[8];
            float dot = 0.f;
            if (own_zone) {
                load8_f16(a.own.k_pool + r0 + d0, kr);
                load8_f16(a.own.v_pool + r0 + d0, vr);
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], kr[j], dot);
            } else {
                const size_t r1 = (size_t) meta.y * kDim;
                load8_f16(a.donor.k_pool + r0 + d0, kr);
                load8_f16(a.donor.k_pool + r1 + d0, k1);
                load8_f16(a.donor.v_pool + r0 + d0, vr);
                load8_f16(a.donor.v_pool + r1 + d0, v1);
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

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, s_m[w]);
    float wg[kAttnWarps];
    float ltot = 0.f;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
        wg[w] = (s_m[w] == -INFINITY) ? 0.f : __expf(s_m[w] - M);
        ltot += wg[w] * s_l[w];
    }
    const float inv = ltot > 0.f ? 1.f / ltot : 0.f;
    const bool out_dim = tid < kDim;
#pragma unroll
    for (int j = 0; j < 8; ++j) s_part[warp][d0 + j] = acc_own[j];
    __syncthreads();
    if (out_dim) {
        float oo = 0.f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) oo += wg[w] * s_part[w][tid];
        a.out_own[base + tid] = oo * inv;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) s_part[warp][d0 + j] = acc_h0[j];
    __syncthreads();
    if (out_dim) {
        float oh0 = 0.f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) oh0 += wg[w] * s_part[w][tid];
        a.out_h0[base + tid] = oh0 * inv;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) s_part[warp][d0 + j] = acc_h1[j];
    __syncthreads();
    if (out_dim) {
        float oh1 = 0.f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) oh1 += wg[w] * s_part[w][tid];
        a.out_h1[base + tid] = oh1 * inv;
    }
}

// ================= 3. output combine (pre-gate) =================
//
// o_lin[d] = sum_{k<512} oh[k] * mv_hi[k, group*256 + d], oh = cat(out_h0, out_h1)
// comb = out_own + o_lin (+ tanh((silu(oh_u @ dyno_w1) * (qn_u @ dyno_wq)) @ dyno_w2) * rms(o_lin))
__global__ void __launch_bounds__(kThreads)
combine_kernel(const float* __restrict__ out_own, const float* __restrict__ out_h0,
               const float* __restrict__ out_h1, const float* __restrict__ qcur, LastkvLayerWeights w,
               float* __restrict__ out) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = head / kGroup;
    const size_t base = (size_t) head * kDim;

    __shared__ float s_oh[2 * kDim];
    __shared__ float s_qn[kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_red[kWarps];
    __shared__ float s_part[kWarps][kDim];

    if (tid < kDim) {
        s_oh[tid] = out_h0[base + tid];
        s_oh[kDim + tid] = out_h1[base + tid];
    }
    if (tid < kNope) s_qn[tid] = qcur[base + kRot + tid];
    __syncthreads();

    const bool has_dyno = w.dyno_w1 != nullptr && w.dyno_wq != nullptr && w.dyno_w2 != nullptr;
    if (has_dyno) {
        float ss_oh = 0.f;
        for (int d = tid; d < 2 * kDim; d += kThreads) ss_oh += s_oh[d] * s_oh[d];
        const float rms_oh = sqrtf(block_sum(ss_oh, s_red) / (float) (2 * kDim) + 1e-6f);
        float ss_qn = tid < kNope ? s_qn[tid] * s_qn[tid] : 0.f;
        const float rms_qn = sqrtf(block_sum(ss_qn, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            const float* w1 = w.dyno_w1 + (size_t) head * (2 * kDim) * kDynRank + tid;
            const float* wq = w.dyno_wq + (size_t) head * kNope * kDynRank + tid;
            float a1 = 0.f, aq = 0.f;
            for (int d = 0; d < 2 * kDim; d += 4) {
                a1 += s_oh[d + 0] * w1[(size_t) (d + 0) * kDynRank];
                a1 += s_oh[d + 1] * w1[(size_t) (d + 1) * kDynRank];
                a1 += s_oh[d + 2] * w1[(size_t) (d + 2) * kDynRank];
                a1 += s_oh[d + 3] * w1[(size_t) (d + 3) * kDynRank];
            }
            for (int d = 0; d < kNope; d += 4) {
                aq += s_qn[d + 0] * wq[(size_t) (d + 0) * kDynRank];
                aq += s_qn[d + 1] * wq[(size_t) (d + 1) * kDynRank];
                aq += s_qn[d + 2] * wq[(size_t) (d + 2) * kDynRank];
                aq += s_qn[d + 3] * wq[(size_t) (d + 3) * kDynRank];
            }
            s_prod[tid] = silu(a1 / rms_oh) * (aq / rms_qn);
        }
        __syncthreads();
    }

    // o_lin[tid] = sum_k s_oh[k] * mv_hi[k, grp*256 + tid]
    const float* mv = w.mv_hi + (size_t) grp * kDim;
    float o0[4] = {}, o1[4] = {};
    for (int k = warp; k < 2 * kDim; k += kWarps) {
        const float oh = s_oh[k];
        const float4 a = __ldg(reinterpret_cast<const float4*>(mv + (size_t) k * (2 * kDim) + lane * 4));
        const float4 b = __ldg(reinterpret_cast<const float4*>(mv + (size_t) k * (2 * kDim) + 128 + lane * 4));
        o0[0] += oh * a.x; o0[1] += oh * a.y; o0[2] += oh * a.z; o0[3] += oh * a.w;
        o1[0] += oh * b.x; o1[1] += oh * b.y; o1[2] += oh * b.z; o1[3] += oh * b.w;
    }
    *reinterpret_cast<float4*>(&s_part[warp][lane * 4]) = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(&s_part[warp][128 + lane * 4]) = make_float4(o1[0], o1[1], o1[2], o1[3]);
    __syncthreads();
    float olin = 0.f;
#pragma unroll
    for (int ww = 0; ww < kWarps; ++ww) olin += s_part[ww][tid];

    const size_t off = base + tid;
    float val = out_own[off] + olin;
    if (has_dyno) {
        const float ol_rms = sqrtf(block_sum(olin * olin, s_red) / (float) kDim + 1e-6f);
        float d0[4] = {}, d1[4] = {};
        for (int r = warp; r < kDynRank; r += kWarps) {
            const float pr = s_prod[r];
            const float* rowp = w.dyno_w2 + ((size_t) head * kDynRank + r) * kDim;
            const float4 a = __ldg(reinterpret_cast<const float4*>(rowp + lane * 4));
            const float4 b = __ldg(reinterpret_cast<const float4*>(rowp + 128 + lane * 4));
            d0[0] += pr * a.x; d0[1] += pr * a.y; d0[2] += pr * a.z; d0[3] += pr * a.w;
            d1[0] += pr * b.x; d1[1] += pr * b.y; d1[2] += pr * b.z; d1[3] += pr * b.w;
        }
        *reinterpret_cast<float4*>(&s_part[warp][lane * 4]) = make_float4(d0[0], d0[1], d0[2], d0[3]);
        *reinterpret_cast<float4*>(&s_part[warp][128 + lane * 4]) = make_float4(d1[0], d1[1], d1[2], d1[3]);
        __syncthreads();
        float dq = 0.f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) dq += s_part[ww][tid];
        val += tanhf(dq) * ol_rms;
    }
    out[off] = val;
}

}  // namespace

bool lastkv_supported(const QsaShapes& s) { return check_geometry(s, "supported", true); }

void lastkv_project_q(const float* qcur, const LastkvLayerWeights& w, float* q_hi0, float* q_hi1, void* stream) {
    if (!qcur || !q_hi0 || !q_hi1 || !w.mk_nope_hi || !w.mk_rope_a_hi || !w.mk_rope_b_hi) {
        fail("project_q: null input, output or mk_* weight");
        return;
    }
    project_q_kernel<<<kHeads, kThreads, 0, (cudaStream_t) stream>>>(qcur, w, q_hi0, q_hi1);
    check_launch("project_q");
}

void lastkv_attn_step(const float* qcur, const float* q_hi0, const float* q_hi1, const QsaAttnPools& own,
                      const QsaAttnPools& donor, const int32_t* ids, const int32_t* step, int64_t cap, int32_t pos,
                      int64_t chunk_size, int64_t sink_tokens, const QsaShapes& s, float* out_own, float* out_h0,
                      float* out_h1, void* stream) {
    (void) pos;   // the kernel reads the position from step[kStepPos]; the host scalar is not capturable
    if (!check_geometry(s, "attn_step")) return;
    if (!qcur || !q_hi0 || !q_hi1 || !ids || !step || !out_own || !out_h0 || !out_h1 || cap <= 0) {
        fail("attn_step: null input/output or non-positive cap");
        return;
    }
    if (!pools_usable(own) || !pools_usable(donor)) {
        fail("attn_step: own and donor pools must be fp16 (k_pool, v_pool, page_table non-null)");
        return;
    }
    if (chunk_size < 1) {
        fail("attn_step: chunk_size must be positive");
        return;
    }
    AttnArgs a{};
    a.qcur = qcur;
    a.q_hi0 = q_hi0;
    a.q_hi1 = q_hi1;
    a.own = own;
    a.donor = donor;
    a.ids = ids;
    a.step = step;
    a.page_size = (int32_t) s.page_size;
    a.chunk_size = chunk_size;
    a.sink_tokens = sink_tokens;
    a.out_own = out_own;
    a.out_h0 = out_h0;
    a.out_h1 = out_h1;
    attn_kernel<<<kHeads, kAttnThreads, 0, (cudaStream_t) stream>>>(a);
    check_launch("attn_step");
}

void lastkv_combine(const float* out_own, const float* out_h0, const float* out_h1, const float* qcur,
                    const LastkvLayerWeights& w, float* out, void* stream) {
    if (!out_own || !out_h0 || !out_h1 || !qcur || !out || !w.mv_hi) {
        fail("combine: null input, output or mv_hi weight");
        return;
    }
    combine_kernel<<<kHeads, kThreads, 0, (cudaStream_t) stream>>>(out_own, out_h0, out_h1, qcur, w, out);
    check_launch("combine");
}

}  // namespace basalt::kernels
