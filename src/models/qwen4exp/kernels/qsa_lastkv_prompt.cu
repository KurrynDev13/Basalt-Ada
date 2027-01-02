// src/models/qwen4exp/kernels/qsa_lastkv_prompt.cu - see include/basalt/models/qwen4exp/kernels/qsa_lastkv.hpp.
//
// Correctness-first prompt (prefill) LastKV attention: one block per (query, query head), the projection /
// joint-softmax two-zone attention / combine math mirroring qsa_lastkv.cu's decode kernels, with the prefill zone
// clamp (`donor_after_consumer`: selected ids >= batch_start_pos are own-zone).  Optionally applies the prompt path's
// output gate in the epilogue.
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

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

__device__ __forceinline__ float h2f(uint16_t b) { return f32_from_f16(b); }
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
    int64_t batch_start_pos;
    int64_t chunk_size;
    int64_t sink_tokens;
    bool donor_after_consumer;
    int32_t page_size;
};

__global__ void __launch_bounds__(kThreads)
prompt_kernel(PromptArgs a) {
    const int qi = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int grp = head / kGroup;
    const int kvh = grp;
    const int64_t qpos = a.batch_start_pos + qi;

    __shared__ float s_q[kDim];
    __shared__ float s_proj[2 * kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_oh[2 * kDim];
    __shared__ float s_red[kWarps];
    __shared__ float s_m, s_l, s_alpha, s_p;

    // ---- query row
    if (a.bf16) {
        const uint16_t* q16 = static_cast<const uint16_t*>(a.q);
        s_q[tid] = f32_from_bf16(q16[((size_t) qi * kHeads + head) * kDim + tid]);
    } else {
        s_q[tid] = static_cast<const float*>(a.q)[((size_t) qi * kHeads + head) * kDim + tid];
    }
    __syncthreads();

    // ---- xhdual query pre-transform (project_q_kernel's math, one head)
    for (int o = tid; o < 2 * kNope; o += kThreads) {
        const float* row = a.w.mk_nope_hi + (size_t) o * (2 * kNope) + (size_t) grp * kNope;
        float acc = 0.f;
        for (int din = 0; din < kNope; ++din) acc += s_q[kRot + din] * row[din];
        s_proj[o] = acc;
    }
    __syncthreads();

    const bool has_dynq = a.w.dynq_w1 != nullptr && a.w.dynq_w2 != nullptr && a.w.dynq_w3 != nullptr;
    if (has_dynq) {
        float ss = 0.f;
        for (int d = tid; d < kNope; d += kThreads) ss += s_q[kRot + d] * s_q[kRot + d];
        const float rms_qn = sqrtf(block_sum(ss, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            float a1 = 0.f, a3 = 0.f;
            for (int din = 0; din < kNope; ++din) {
                const float qn = s_q[kRot + din] / rms_qn;
                const size_t base = ((size_t) head * kNope + din) * kDynRank + tid;
                a1 += qn * a.w.dynq_w1[base];
                a3 += qn * a.w.dynq_w3[base];
            }
            s_prod[tid] = silu(a1) * a3;
        }
        __syncthreads();
        float ss2 = 0.f;
        for (int o = tid; o < 2 * kNope; o += kThreads) ss2 += s_proj[o] * s_proj[o];
        const float rms_proj = sqrtf(block_sum(ss2, s_red) / (float) (2 * kNope) + 1e-6f);
        for (int q = tid; q < 2 * kNope; q += kThreads) {
            float dq = 0.f;
            for (int r = 0; r < kDynRank; ++r)
                dq += s_prod[r] * a.w.dynq_w2[((size_t) head * kDynRank + r) * (2 * kNope) + q];
            s_proj[q] += tanhf(dq) * rms_proj;
        }
        __syncthreads();
    }

    float q0_d, q1_d;
    if (tid < kRot) {
        const int r = tid & (kHalfR - 1);
        const bool second = (tid & kHalfR) != 0;
        const float v0 = s_q[r], v1 = s_q[kHalfR + r];
        const size_t ao0 = (size_t) grp * kHalfR + r;
        const float a0 = a.w.mk_rope_a_hi[ao0], b0 = a.w.mk_rope_b_hi[ao0];
        q0_d = second ? (-b0 * v0 + a0 * v1) : (a0 * v0 + b0 * v1);
        const size_t ao1 = (size_t) (kKvHeads + grp) * kHalfR + r;
        const float a1 = a.w.mk_rope_a_hi[ao1], b1 = a.w.mk_rope_b_hi[ao1];
        q1_d = second ? (-b1 * v0 + a1 * v1) : (a1 * v0 + b1 * v1);
    } else {
        const int o = tid - kRot;
        q0_d = s_proj[o];
        q1_d = s_proj[kNope + o];
    }
    const float q_d = s_q[tid];

    // ---- two-zone joint-softmax attention
    const int width = a.steps[(size_t) qi * kStepCount + kStepWidth];
    const int32_t* ids = a.ids + (size_t) qi * a.cap;
    const int ps = a.page_size;
    const float scale = 1.f / sqrtf((float) kDim);
    const int64_t own_start = qpos - a.chunk_size + 1;
    if (tid == 0) {
        s_m = -INFINITY;
        s_l = 0.f;
    }
    __syncthreads();

    float acc_own = 0.f, acc_h0 = 0.f, acc_h1 = 0.f;
    for (int i = 0; i < width; ++i) {
        const int32_t id = ids[i];
        const int pg = id / ps;
        const int off = id - pg * ps;
        const bool own_zone = ((int64_t) id >= own_start) || ((int64_t) id < a.sink_tokens) ||
                              (a.donor_after_consumer && (int64_t) id >= a.batch_start_pos);
        // An invalid page (a streamed table's sentinel) scores -inf with zero value: every thread still reaches
        // block_sum's barriers, with prod 0, and the softmax update keeps the state unchanged.
        float prod = 0.f, v0 = 0.f, v1 = 0.f;
        bool valid = false;
        if (own_zone) {
            const long long page = (long long) a.own.page_table[pg];
            valid = page >= 0;
            if (valid) {
                const long long row = (page * kKvHeads + kvh) * ps + off;
                prod = q_d * h2f(a.own.k_pool[(size_t) row * kDim + tid]);
                v0 = h2f(a.own.v_pool[(size_t) row * kDim + tid]);
            }
        } else {
            const long long page = (long long) a.donor.page_table[pg];
            valid = page >= 0;
            if (valid) {
                const long long row0 = (page * kKvHeads + 0) * ps + off;
                const long long row1 = (page * kKvHeads + 1) * ps + off;
                prod = q0_d * h2f(a.donor.k_pool[(size_t) row0 * kDim + tid]) +
                       q1_d * h2f(a.donor.k_pool[(size_t) row1 * kDim + tid]);
                v0 = h2f(a.donor.v_pool[(size_t) row0 * kDim + tid]);
                v1 = h2f(a.donor.v_pool[(size_t) row1 * kDim + tid]);
            }
        }
        const float raw = block_sum(prod, s_red) * scale;
        const float score = valid ? raw : -INFINITY;
        if (tid == 0) {
            const float m_old = s_m;
            const float m_new = fmaxf(m_old, score);
            const float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);
            const float p = (score == -INFINITY) ? 0.f : expf(score - m_new);
            s_alpha = alpha;
            s_p = p;
            s_m = m_new;
            s_l = s_l * alpha + p;
        }
        __syncthreads();
        const float alpha = s_alpha, p = s_p;
        acc_own *= alpha;
        acc_h0 *= alpha;
        acc_h1 *= alpha;
        if (own_zone) {
            acc_own += p * v0;
        } else {
            acc_h0 += p * v0;
            acc_h1 += p * v1;
        }
    }
    __syncthreads();
    const float l = s_l;
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const float out_own_d = acc_own * inv;
    const float out_h0_d = acc_h0 * inv;
    const float out_h1_d = acc_h1 * inv;

    // ---- combine (pre-gate): mv_hi + bounded dyno
    s_oh[tid] = out_h0_d;
    s_oh[kDim + tid] = out_h1_d;
    __syncthreads();
    const bool has_dyno = a.w.dyno_w1 != nullptr && a.w.dyno_wq != nullptr && a.w.dyno_w2 != nullptr;
    if (has_dyno) {
        float ss_oh = 0.f;
        for (int d = tid; d < 2 * kDim; d += kThreads) ss_oh += s_oh[d] * s_oh[d];
        const float rms_oh = sqrtf(block_sum(ss_oh, s_red) / (float) (2 * kDim) + 1e-6f);
        float ss_qn = tid < kNope ? s_q[kRot + tid] * s_q[kRot + tid] : 0.f;
        const float rms_qn = sqrtf(block_sum(ss_qn, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            const float inv_oh = 1.f / rms_oh;
            const float inv_qn = 1.f / rms_qn;
            float a1 = 0.f, aq = 0.f;
            for (int d = 0; d < 2 * kDim; ++d)
                a1 += s_oh[d] * inv_oh * a.w.dyno_w1[((size_t) head * (2 * kDim) + d) * kDynRank + tid];
            for (int d = 0; d < kNope; ++d)
                aq += s_q[kRot + d] * inv_qn * a.w.dyno_wq[((size_t) head * kNope + d) * kDynRank + tid];
            s_prod[tid] = silu(a1) * aq;
        }
        __syncthreads();
    }

    const size_t mvcol = (size_t) grp * kDim + tid;
    float olin = 0.f;
    for (int k = 0; k < 2 * kDim; ++k) olin += s_oh[k] * a.w.mv_hi[(size_t) k * (2 * kDim) + mvcol];
    float val = out_own_d + olin;
    if (has_dyno) {
        const float ol_rms = sqrtf(block_sum(olin * olin, s_red) / (float) kDim + 1e-6f);
        float dq = 0.f;
        for (int r = 0; r < kDynRank; ++r)
            dq += s_prod[r] * a.w.dyno_w2[((size_t) head * kDynRank + r) * kDim + tid];
        val += tanhf(dq) * ol_rms;
    }

    const size_t row = ((size_t) qi * kHeads + head) * kDim;
    if (a.out16 != nullptr) {
        const size_t goff = ((size_t) qi * kHeads + head) * (2 * kDim) + kDim + tid;
        float g;
        if (a.bf16) g = f32_from_bf16(static_cast<const uint16_t*>(a.q_full)[goff]);
        else g = static_cast<const float*>(a.q_full)[goff];
        a.out16[row + tid] = f16_from_f32(val * (1.f / (1.f + expf(-g))));
    } else {
        a.out[row + tid] = val;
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
    PromptArgs a;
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
    a.batch_start_pos = batch_start_pos;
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
