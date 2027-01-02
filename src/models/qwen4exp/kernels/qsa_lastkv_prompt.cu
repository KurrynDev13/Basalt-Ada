// src/models/qwen4exp/kernels/qsa_lastkv_prompt.cu - see include/basalt/models/qwen4exp/kernels/qsa_lastkv.hpp.
//
// Prompt (prefill) LastKV attention: one block per (query, query head), the projection / joint-softmax two-zone
// attention / combine math mirroring qsa_lastkv.cu's decode kernels, with the prefill zone clamp
// (`donor_after_consumer`: selected ids >= the batch's first row step[kStepPos] are own-zone).  Optionally applies
// the prompt path's
// output gate in the epilogue.  Attention splits selected ids over the 8 warps with vectorized pool loads and
// no per-id block barrier; projection/combine share the coalesced layouts of the multi-row kernels.
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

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

void fail(const char* what) { basalt::log::error("basalt", "qsa_lastkv_prompt: %s", what); }

bool check_geometry(const QsaShapes& s, const char* who) {
    if (s.n_head == kHeads && s.n_head_kv == kKvHeads && s.head_dim == kDim && s.n_rot == kRot && s.page_size >= 1)
        return true;
    basalt::log::error("basalt",
                       "qsa_lastkv_prompt: %s: unsupported geometry (need n_head 16, n_head_kv 2, head_dim 256, "
                       "n_rot 64, page_size >= 1)",
                       who);
    return false;
}

bool pools_usable(const QsaAttnPools& p) {
    return p.k_pool != nullptr && p.v_pool != nullptr && p.page_table != nullptr;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_lastkv_prompt: %s launch: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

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

struct PromptArgs {
    const void* q;
    const void* q_full;
    float* out;
    uint16_t* out16;
    bool bf16;
    LastkvLayerWeights w;
    QsaAttnPools own;
    QsaAttnPools donor;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap;
    int64_t chunk_size;
    int64_t sink_tokens;
    bool donor_after_consumer;
    int32_t page_size;
};

__global__ void __launch_bounds__(kThreads, 2)
prompt_kernel(PromptArgs a) {
    const int qi = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = head / kGroup;
    const int kvh = grp;

    __shared__ float s_q[kDim];
    __shared__ float s_proj[2 * kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_oh[2 * kDim];
    __shared__ float s_red[kWarps];
    __shared__ float s_m[kWarps], s_l[kWarps];
    __shared__ float s_att_own[kWarps][kDim], s_att_h0[kWarps][kDim], s_att_h1[kWarps][kDim];
    __shared__ float s_part[kWarps][kDim];
    __shared__ int2 s_meta[kThreads];   // row0 (-1 invalid), row1 (-2 own zone)

    // ---- query row
    if (a.bf16) {
        const uint16_t* q16 = static_cast<const uint16_t*>(a.q);
        s_q[tid] = f32_from_bf16(q16[((size_t) qi * kHeads + head) * kDim + tid]);
    } else {
        s_q[tid] = static_cast<const float*>(a.q)[((size_t) qi * kHeads + head) * kDim + tid];
    }
    __syncthreads();

    // ---- xhdual query pre-transform (project_q_kernel's math, one head): warp per output row
    float qn[6];
#pragma unroll
    for (int s = 0; s < 6; ++s) qn[s] = s_q[kRot + s * 32 + lane];
#pragma unroll 2
    for (int o = warp; o < 2 * kNope; o += kWarps) {
        const float* wrow = a.w.mk_nope_hi + (size_t) o * (2 * kNope) + (size_t) grp * kNope;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 6; ++s) acc += qn[s] * __ldg(wrow + s * 32 + lane);
        acc = warp_sum(acc);
        if (lane == 0) s_proj[o] = acc;
    }
    __syncthreads();

    const bool has_dynq = a.w.dynq_w1 != nullptr && a.w.dynq_w2 != nullptr && a.w.dynq_w3 != nullptr;
    if (has_dynq) {
        float ss = tid < kNope ? s_q[kRot + tid] * s_q[kRot + tid] : 0.f;
        const float rms_qn = sqrtf(block_sum(ss, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            const float inv = 1.f / rms_qn;
            float a1 = 0.f, a3 = 0.f;
            for (int din = 0; din < kNope; ++din) {
                const float qn_d = s_q[kRot + din] * inv;
                const size_t base = ((size_t) head * kNope + din) * kDynRank + tid;
                a1 += qn_d * __ldg(a.w.dynq_w1 + base);
                a3 += qn_d * __ldg(a.w.dynq_w3 + base);
            }
            s_prod[tid] = silu(a1) * a3;
        }
        __syncthreads();
        float ss2 = 0.f;
        for (int o = tid; o < 2 * kNope; o += kThreads) ss2 += s_proj[o] * s_proj[o];
        const float rms_proj = sqrtf(block_sum(ss2, s_red) / (float) (2 * kNope) + 1e-6f);
        if (tid < (2 * kNope) / 4) {
            const int q0 = tid * 4;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            for (int r = 0; r < kDynRank; ++r) {
                const float pr = s_prod[r];
                const float4 wv = __ldg(reinterpret_cast<const float4*>(
                    a.w.dynq_w2 + ((size_t) head * kDynRank + r) * (2 * kNope) + q0));
                d0 += pr * wv.x; d1 += pr * wv.y; d2 += pr * wv.z; d3 += pr * wv.w;
            }
            s_proj[q0 + 0] += tanhf(d0) * rms_proj;
            s_proj[q0 + 1] += tanhf(d1) * rms_proj;
            s_proj[q0 + 2] += tanhf(d2) * rms_proj;
            s_proj[q0 + 3] += tanhf(d3) * rms_proj;
        }
        __syncthreads();
    }

    // Per-lane 8 dims of the raw query and both transformed queries.
    const int d0 = lane * 8;
    float qr[8], q0r[8], q1r[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = d0 + j;
        qr[j] = s_q[d];
        if (d < kRot) {
            const int r = d & (kHalfR - 1);
            const bool second = (d & kHalfR) != 0;
            const float v0 = s_q[r], v1 = s_q[kHalfR + r];
            const size_t ao0 = (size_t) grp * kHalfR + r;
            const float a0 = __ldg(a.w.mk_rope_a_hi + ao0), b0 = __ldg(a.w.mk_rope_b_hi + ao0);
            q0r[j] = second ? (-b0 * v0 + a0 * v1) : (a0 * v0 + b0 * v1);
            const size_t ao1 = (size_t) (kKvHeads + grp) * kHalfR + r;
            const float a1 = __ldg(a.w.mk_rope_a_hi + ao1), b1 = __ldg(a.w.mk_rope_b_hi + ao1);
            q1r[j] = second ? (-b1 * v0 + a1 * v1) : (a1 * v0 + b1 * v1);
        } else {
            const int o = d - kRot;
            q0r[j] = s_proj[o];
            q1r[j] = s_proj[kNope + o];
        }
    }

    // ---- two-zone joint-softmax attention
    const int32_t* step_row = a.steps + (size_t) qi * kStepCount;
    const int width = __ldg(step_row + kStepWidth);
    const int32_t* ids = a.ids + (size_t) qi * a.cap;
    const int ps = a.page_size;
    const float scale = 1.f / sqrtf((float) kDim);
    // Zone split and prefill clamp come from the device step buffer (a captured graph freezes host scalars).
    const int64_t qpos = (int64_t) __ldg(step_row + kStepPos);
    const int64_t batch_pos = (int64_t) __ldg(a.steps + kStepPos);
    const int64_t own_start = qpos - a.chunk_size + 1;

    float m = -INFINITY, l = 0.f;
    float acc_own[8] = {}, acc_h0[8] = {}, acc_h1[8] = {};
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
                                      (a.donor_after_consumer && (int64_t) id >= batch_pos);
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
        const int n = width - base_i < kThreads ? width - base_i : kThreads;
        for (int loc = warp; loc < n; loc += kWarps) {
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
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_att_own[warp][d0 + j] = acc_own[j];
        s_att_h0[warp][d0 + j] = acc_h0[j];
        s_att_h1[warp][d0 + j] = acc_h1[j];
    }
    __syncthreads();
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
    const int d = tid;
    float oo = 0.f, oh0 = 0.f, oh1 = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        oo += wg[w] * s_att_own[w][d];
        oh0 += wg[w] * s_att_h0[w][d];
        oh1 += wg[w] * s_att_h1[w][d];
    }
    const float out_own_d = oo * inv;
    const float out_h0_d = oh0 * inv;
    const float out_h1_d = oh1 * inv;

    // ---- combine (pre-gate): mv_hi + bounded dyno
    s_oh[d] = out_h0_d;
    s_oh[kDim + d] = out_h1_d;
    __syncthreads();
    const bool has_dyno = a.w.dyno_w1 != nullptr && a.w.dyno_wq != nullptr && a.w.dyno_w2 != nullptr;
    if (has_dyno) {
        float ss_oh = 0.f;
        for (int dd = tid; dd < 2 * kDim; dd += kThreads) ss_oh += s_oh[dd] * s_oh[dd];
        const float rms_oh = sqrtf(block_sum(ss_oh, s_red) / (float) (2 * kDim) + 1e-6f);
        float ss_qn = tid < kNope ? s_q[kRot + tid] * s_q[kRot + tid] : 0.f;
        const float rms_qn = sqrtf(block_sum(ss_qn, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            const float* w1 = a.w.dyno_w1 + (size_t) head * (2 * kDim) * kDynRank + tid;
            const float* wq = a.w.dyno_wq + (size_t) head * kNope * kDynRank + tid;
            float a1 = 0.f, aq = 0.f;
            for (int dd = 0; dd < 2 * kDim; dd += 4) {
                a1 += s_oh[dd + 0] * w1[(size_t) (dd + 0) * kDynRank];
                a1 += s_oh[dd + 1] * w1[(size_t) (dd + 1) * kDynRank];
                a1 += s_oh[dd + 2] * w1[(size_t) (dd + 2) * kDynRank];
                a1 += s_oh[dd + 3] * w1[(size_t) (dd + 3) * kDynRank];
            }
            for (int dd = 0; dd < kNope; dd += 4) {
                aq += s_q[kRot + dd + 0] * wq[(size_t) (dd + 0) * kDynRank];
                aq += s_q[kRot + dd + 1] * wq[(size_t) (dd + 1) * kDynRank];
                aq += s_q[kRot + dd + 2] * wq[(size_t) (dd + 2) * kDynRank];
                aq += s_q[kRot + dd + 3] * wq[(size_t) (dd + 3) * kDynRank];
            }
            s_prod[tid] = silu(a1 / rms_oh) * (aq / rms_qn);
        }
        __syncthreads();
    }

    const float* mv = a.w.mv_hi + (size_t) grp * kDim;
    float o0[4] = {}, o1[4] = {};
    for (int k = warp; k < 2 * kDim; k += kWarps) {
        const float oh = s_oh[k];
        const float4 av = __ldg(reinterpret_cast<const float4*>(mv + (size_t) k * (2 * kDim) + lane * 4));
        const float4 bv = __ldg(reinterpret_cast<const float4*>(mv + (size_t) k * (2 * kDim) + 128 + lane * 4));
        o0[0] += oh * av.x; o0[1] += oh * av.y; o0[2] += oh * av.z; o0[3] += oh * av.w;
        o1[0] += oh * bv.x; o1[1] += oh * bv.y; o1[2] += oh * bv.z; o1[3] += oh * bv.w;
    }
    *reinterpret_cast<float4*>(&s_part[warp][lane * 4]) = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(&s_part[warp][128 + lane * 4]) = make_float4(o1[0], o1[1], o1[2], o1[3]);
    __syncthreads();
    float olin = 0.f;
#pragma unroll
    for (int ww = 0; ww < kWarps; ++ww) olin += s_part[ww][d];
    float val = out_own_d + olin;
    if (has_dyno) {
        const float ol_rms = sqrtf(block_sum(olin * olin, s_red) / (float) kDim + 1e-6f);
        float dq0[4] = {}, dq1[4] = {};
        for (int r = warp; r < kDynRank; r += kWarps) {
            const float pr = s_prod[r];
            const float* rowp = a.w.dyno_w2 + ((size_t) head * kDynRank + r) * kDim;
            const float4 av = __ldg(reinterpret_cast<const float4*>(rowp + lane * 4));
            const float4 bv = __ldg(reinterpret_cast<const float4*>(rowp + 128 + lane * 4));
            dq0[0] += pr * av.x; dq0[1] += pr * av.y; dq0[2] += pr * av.z; dq0[3] += pr * av.w;
            dq1[0] += pr * bv.x; dq1[1] += pr * bv.y; dq1[2] += pr * bv.z; dq1[3] += pr * bv.w;
        }
        *reinterpret_cast<float4*>(&s_part[warp][lane * 4]) = make_float4(dq0[0], dq0[1], dq0[2], dq0[3]);
        *reinterpret_cast<float4*>(&s_part[warp][128 + lane * 4]) = make_float4(dq1[0], dq1[1], dq1[2], dq1[3]);
        __syncthreads();
        float dq = 0.f;
#pragma unroll
        for (int ww = 0; ww < kWarps; ++ww) dq += s_part[ww][d];
        val += tanhf(dq) * ol_rms;
    }

    const size_t row = ((size_t) qi * kHeads + head) * kDim;
    if (a.out16 != nullptr) {
        const size_t goff = ((size_t) qi * kHeads + head) * (2 * kDim) + kDim + d;
        float g;
        if (a.bf16) g = f32_from_bf16(static_cast<const uint16_t*>(a.q_full)[goff]);
        else g = static_cast<const float*>(a.q_full)[goff];
        a.out16[row + d] = f16_from_f32(val * (1.f / (1.f + expf(-g))));
    } else {
        a.out[row + d] = val;
    }
}

bool launch(const void* q, const void* q_full, bool bf16, const LastkvLayerWeights& w, const QsaAttnPools& own,
            const QsaAttnPools& donor, const int32_t* ids, const int32_t* steps, int64_t cap, int64_t n_q,
            int64_t batch_start_pos, int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer,
            const QsaShapes& s, float* out, uint16_t* out16, void* stream, const char* who) {
    if (!check_geometry(s, who)) return false;
    if (!q || !ids || !steps || cap <= 0 || n_q <= 0 || chunk_size < 1 || !w.mk_nope_hi || !w.mk_rope_a_hi ||
        !w.mk_rope_b_hi || !w.mv_hi) {
        fail("null input/weight or non-positive size");
        return false;
    }
    if (!pools_usable(own) || !pools_usable(donor)) {
        fail("own and donor pools must be fp16 (k_pool, v_pool, page_table non-null)");
        return false;
    }
    if (out16 == nullptr && out == nullptr) {
        fail("no output");
        return false;
    }
    if (out16 != nullptr && !q_full) {
        fail("gated output needs q_full");
        return false;
    }
    (void) batch_start_pos;   // the zone split reads the positions from the device step buffer
    PromptArgs a{};
    a.q = q;
    a.q_full = q_full;
    a.out = out;
    a.out16 = out16;
    a.bf16 = bf16;
    a.w = w;
    a.own = own;
    a.donor = donor;
    a.ids = ids;
    a.steps = steps;
    a.cap = cap;
    a.chunk_size = chunk_size;
    a.sink_tokens = sink_tokens;
    a.donor_after_consumer = donor_after_consumer;
    a.page_size = (int32_t) s.page_size;
    dim3 grid((unsigned) n_q, (unsigned) kHeads);
    prompt_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(a);
    check_launch(who);
    return true;
}

}  // namespace

void lastkv_attn_batch(const float* q, const LastkvLayerWeights& w, const QsaAttnPools& own,
                       const QsaAttnPools& donor, const int32_t* ids, const int32_t* steps, int64_t cap,
                       int64_t n_q, int64_t batch_start_pos, int64_t chunk_size, int64_t sink_tokens,
                       bool donor_after_consumer, const QsaShapes& s, float* out, void* stream) {
    (void) launch(q, nullptr, false, w, own, donor, ids, steps, cap, n_q, batch_start_pos, chunk_size, sink_tokens,
                  donor_after_consumer, s, out, nullptr, stream, "attn_batch");
}

bool lastkv_attn_batch_gated(const void* q, const void* q_full, bool bf16, const LastkvLayerWeights& w,
                             const QsaAttnPools& own, const QsaAttnPools& donor, const int32_t* ids,
                             const int32_t* steps, int64_t cap, int64_t n_q, int64_t batch_start_pos,
                             int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer,
                             const QsaShapes& s, uint16_t* out16, void* stream) {
    return launch(q, q_full, bf16, w, own, donor, ids, steps, cap, n_q, batch_start_pos, chunk_size, sink_tokens,
                  donor_after_consumer, s, nullptr, out16, stream, "attn_batch_gated");
}

}  // namespace basalt::kernels
