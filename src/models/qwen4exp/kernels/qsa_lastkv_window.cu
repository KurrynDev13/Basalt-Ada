// src/models/qwen4exp/kernels/qsa_lastkv_window.cu - multi-row (verify / batch-window) LastKV attention.
//
// The per-row math of qsa_lastkv.cu (xhdual query pre-transform, two-zone joint softmax, pre-gate mv_hi + bounded
// dyno combine) split over `n_q` rows: project_q -> attn_window -> combine_window.  Each row carries its own
// absolute position and selection width in `steps` and its own selection in `ids + row * cap`; the zone split adds
// the batch-window clamp (`donor_after_consumer`: ids >= the segment's first row's position stay own-zone, since the
// donor layer has not appended this window's tokens yet).  The single-session form uses one own/donor pool pair for
// every row; the segment form reads each row's own pools from its slot in the segment table and its donor pools
// from `donor_slots[slot]`.  Correctness-first fp32, 256 threads per (row, head), fp16 pools only.
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/log.hpp"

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

// ================= 1. xhdual query pre-transform over (row, head) =================
__global__ void __launch_bounds__(kThreads)
project_q_window_kernel(const float* __restrict__ qcur, LastkvLayerWeights w, float* __restrict__ q_hi0,
                        float* __restrict__ q_hi1) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int grp = head / kGroup;
    const size_t base = ((size_t) row * kHeads + head) * kDim;
    const float* qh = qcur + base;

    __shared__ float s_proj[2 * kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_red[kWarps];

    for (int o = tid; o < 2 * kNope; o += kThreads) {
        const float* wrow = w.mk_nope_hi + (size_t) o * (2 * kNope) + (size_t) grp * kNope;
        float acc = 0.f;
        for (int din = 0; din < kNope; ++din) acc += qh[kRot + din] * wrow[din];
        s_proj[o] = acc;
    }
    __syncthreads();

    const bool has_dynq = w.dynq_w1 != nullptr && w.dynq_w2 != nullptr && w.dynq_w3 != nullptr;
    if (has_dynq) {
        float ss = 0.f;
        for (int d = tid; d < kNope; d += kThreads) ss += qh[kRot + d] * qh[kRot + d];
        const float rms_qn = sqrtf(block_sum(ss, s_red) / (float) kNope + 1e-6f);
        if (tid < kDynRank) {
            float a1 = 0.f, a3 = 0.f;
            for (int din = 0; din < kNope; ++din) {
                const float qn = qh[kRot + din] / rms_qn;
                const size_t wb = ((size_t) head * kNope + din) * kDynRank + tid;
                a1 += qn * w.dynq_w1[wb];
                a3 += qn * w.dynq_w3[wb];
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
                dq += s_prod[r] * w.dynq_w2[((size_t) head * kDynRank + r) * (2 * kNope) + q];
            s_proj[q] += tanhf(dq) * rms_proj;
        }
        __syncthreads();
    }

    if (tid < kHalfR) {
        const float q0 = qh[tid];
        const float q1 = qh[kHalfR + tid];
        for (int t = 0; t < 2; ++t) {
            const size_t ao = ((size_t) t * kKvHeads + grp) * kHalfR + tid;
            const float a = w.mk_rope_a_hi[ao];
            const float b = w.mk_rope_b_hi[ao];
            float* dst = (t == 0 ? q_hi0 : q_hi1) + base;
            dst[tid] = a * q0 + b * q1;
            dst[kHalfR + tid] = -b * q0 + a * q1;
        }
    }
    for (int o = tid; o < kNope; o += kThreads) {
        q_hi0[base + kRot + o] = s_proj[o];
        q_hi1[base + kRot + o] = s_proj[kNope + o];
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
    const int kvh = head / kGroup;
    const int ps = a.page_size;
    const float scale = 1.f / sqrtf((float) kDim);
    const size_t base = ((size_t) row * kHeads + head) * kDim;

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

    __shared__ float s_red[kWarps];
    __shared__ float s_m, s_l, s_alpha, s_p;
    if (tid == 0) {
        s_m = -INFINITY;
        s_l = 0.f;
    }
    __syncthreads();

    const float q = a.qcur[base + tid];
    const float q0 = a.q_hi0[base + tid];
    const float q1 = a.q_hi1[base + tid];
    float acc_own = 0.f, acc_h0 = 0.f, acc_h1 = 0.f;
    const int64_t own_start = pos - a.chunk_size + 1;

    for (int i = 0; i < width; ++i) {
        const int32_t id = ids[i];
        const int pg = id / ps;
        const int off = id - pg * ps;
        const bool own_zone = ((int64_t) id >= own_start) || ((int64_t) id < a.sink_tokens) ||
                              (a.donor_after_consumer && (int64_t) id >= win_start);
        // An invalid page (a streamed table's sentinel) scores -inf with zero value: every thread still reaches
        // block_sum's barriers, with prod 0, and the softmax update keeps the state unchanged.
        float prod = 0.f, v0 = 0.f, v1 = 0.f;
        bool valid = false;
        if (own_zone) {
            const long long page = (long long) own.page_table[pg];
            valid = page >= 0;
            if (valid) {
                const long long r = (page * kKvHeads + kvh) * ps + off;
                prod = q * h2f(own.k_pool[(size_t) r * kDim + tid]);
                v0 = h2f(own.v_pool[(size_t) r * kDim + tid]);
            }
        } else {
            const long long page = (long long) donor.page_table[pg];
            valid = page >= 0;
            if (valid) {
                const long long r0 = (page * kKvHeads + 0) * ps + off;
                const long long r1 = (page * kKvHeads + 1) * ps + off;
                prod = q0 * h2f(donor.k_pool[(size_t) r0 * kDim + tid]) +
                       q1 * h2f(donor.k_pool[(size_t) r1 * kDim + tid]);
                v0 = h2f(donor.v_pool[(size_t) r0 * kDim + tid]);
                v1 = h2f(donor.v_pool[(size_t) r1 * kDim + tid]);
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
    a.out_own[base + tid] = acc_own * inv;
    a.out_h0[base + tid] = acc_h0 * inv;
    a.out_h1[base + tid] = acc_h1 * inv;
}

// ================= 3. output combine (pre-gate) over (row, head) =================
__global__ void __launch_bounds__(kThreads)
combine_window_kernel(const float* __restrict__ out_own, const float* __restrict__ out_h0,
                      const float* __restrict__ out_h1, const float* __restrict__ qcur, LastkvLayerWeights w,
                      float* __restrict__ out) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int grp = head / kGroup;
    const size_t base = ((size_t) row * kHeads + head) * kDim;

    __shared__ float s_oh[2 * kDim];
    __shared__ float s_qn[kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_red[kWarps];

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
            const float inv_oh = 1.f / rms_oh;
            const float inv_qn = 1.f / rms_qn;
            float a1 = 0.f, aq = 0.f;
            for (int d = 0; d < 2 * kDim; ++d)
                a1 += s_oh[d] * inv_oh * w.dyno_w1[((size_t) head * (2 * kDim) + d) * kDynRank + tid];
            for (int d = 0; d < kNope; ++d)
                aq += s_qn[d] * inv_qn * w.dyno_wq[((size_t) head * kNope + d) * kDynRank + tid];
            s_prod[tid] = silu(a1) * aq;
        }
        __syncthreads();
    }

    const size_t mvcol = (size_t) grp * kDim + tid;
    float olin = 0.f;
    for (int k = 0; k < 2 * kDim; ++k) olin += s_oh[k] * w.mv_hi[(size_t) k * (2 * kDim) + mvcol];

    float val = out_own[base + tid] + olin;
    if (has_dyno) {
        const float ol_rms = sqrtf(block_sum(olin * olin, s_red) / (float) kDim + 1e-6f);
        float dq = 0.f;
        for (int r = 0; r < kDynRank; ++r)
            dq += s_prod[r] * w.dyno_w2[((size_t) head * kDynRank + r) * kDim + tid];
        val += tanhf(dq) * ol_rms;
    }
    out[base + tid] = val;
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
    const dim3 grid((unsigned) kHeads, (unsigned) n_q);
    project_q_window_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(qcur, w, q_hi0, q_hi1);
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
    const dim3 grid((unsigned) kHeads, (unsigned) n_q);
    combine_window_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(out_own, out_h0, out_h1, qcur, w, out);
    return check_launch("combine_window");
}

}  // namespace basalt::kernels
