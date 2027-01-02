// src/models/qwen4exp/kernels/qsa_lastkv.cu - see include/basalt/models/qwen4exp/kernels/qsa_lastkv.hpp.
//
// Straightforward correctness-first kernels: one block per query head, 256 threads (one per head_dim lane),
// fp32 throughout, full fp16 -> fp32 decode of the pools.  Projections use one block per query head with
// shared-memory dot loops; attention streams the selected ids serially with an online softmax and block-wide
// dot reductions.  No split-K, no tensor cores, no fast-math assumptions.
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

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

__device__ __forceinline__ float h2f(uint16_t b) { return f32_from_f16(b); }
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
    const int grp = head / kGroup;
    const float* qh = qcur + (size_t) head * kDim;

    __shared__ float s_proj[2 * kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_red[kWarps];

    // NoPE projection: 384 output rows, each a 192-element dot against q's NoPE tail.
    for (int o = tid; o < 2 * kNope; o += kThreads) {
        const float* row = w.mk_nope_hi + (size_t) o * (2 * kNope) + (size_t) grp * kNope;
        float acc = 0.f;
        for (int din = 0; din < kNope; ++din) acc += qh[kRot + din] * row[din];
        s_proj[o] = acc;
    }
    __syncthreads();

    const bool has_dynq = w.dynq_w1 != nullptr && w.dynq_w2 != nullptr && w.dynq_w3 != nullptr;
    if (has_dynq) {
        // RMS of the raw query NoPE tail (per query head).
        float ss = 0.f;
        for (int d = tid; d < kNope; d += kThreads) ss += qh[kRot + d] * qh[kRot + d];
        const float rms_qn = sqrtf(block_sum(ss, s_red) / (float) kNope + 1e-6f);

        // h1, h3 [head, 192, 128]; s_prod[r] = silu(h1[r]) * h3[r].
        if (tid < kDynRank) {
            float a1 = 0.f, a3 = 0.f;
            for (int din = 0; din < kNope; ++din) {
                const float qn = qh[kRot + din] / rms_qn;
                const size_t base = ((size_t) head * kNope + din) * kDynRank + tid;
                a1 += qn * w.dynq_w1[base];
                a3 += qn * w.dynq_w3[base];
            }
            s_prod[tid] = (a1 / (1.f + expf(-a1))) * a3;
        }
        __syncthreads();

        // RMS of the base NoPE projection (384 dims).
        float ss2 = 0.f;
        for (int o = tid; o < 2 * kNope; o += kThreads) ss2 += s_proj[o] * s_proj[o];
        const float rms_proj = sqrtf(block_sum(ss2, s_red) / (float) (2 * kNope) + 1e-6f);

        // dq = (silu(h1) * h3) @ dynq_w2[head] [128, 384]; add tanh(dq) * rms_proj.
        for (int q = tid; q < 2 * kNope; q += kThreads) {
            float dq = 0.f;
            for (int r = 0; r < kDynRank; ++r)
                dq += s_prod[r] * w.dynq_w2[((size_t) head * kDynRank + r) * (2 * kNope) + q];
            s_proj[q] += tanhf(dq) * rms_proj;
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
    int32_t pos;
    int32_t page_size;
    int64_t chunk_size;
    int64_t sink_tokens;
    float* out_own;
    float* out_h0;
    float* out_h1;
};

__global__ void __launch_bounds__(kThreads)
attn_kernel(AttnArgs a) {
    const int head = blockIdx.x;   // one block per query head
    const int tid = threadIdx.x;   // one lane per head_dim element
    const int kvh = head / kGroup;
    const int ps = a.page_size;
    const float scale = 1.f / sqrtf((float) kDim);
    const int width = a.step[kStepWidth];

    __shared__ float s_red[kWarps];
    __shared__ float s_m, s_l, s_alpha, s_p;

    if (tid == 0) {
        s_m = -INFINITY;
        s_l = 0.f;
    }
    __syncthreads();

    const float q = a.qcur[(size_t) head * kDim + tid];
    const float q0 = a.q_hi0[(size_t) head * kDim + tid];
    const float q1 = a.q_hi1[(size_t) head * kDim + tid];
    float acc_own = 0.f, acc_h0 = 0.f, acc_h1 = 0.f;
    const int64_t own_start = (int64_t) a.pos - a.chunk_size + 1;

    for (int i = 0; i < width; ++i) {
        const int32_t id = a.ids[i];
        const int pg = id / ps;
        const int off = id - pg * ps;
        // Zone and page are uniform across the block: every thread takes the same branch.
        const bool own_zone = ((int64_t) id >= own_start) || ((int64_t) id < a.sink_tokens);
        // An invalid page (a streamed table's sentinel) scores -inf with zero value: every thread still reaches
        // block_sum's barriers, with prod 0, and the softmax update keeps the state unchanged.
        float prod = 0.f, v0 = 0.f, v1 = 0.f;
        bool valid = false;
        if (own_zone) {
            const long long page = (long long) a.own.page_table[pg];
            valid = page >= 0;
            if (valid) {
                const long long row = (page * kKvHeads + kvh) * ps + off;
                prod = q * h2f(a.own.k_pool[(size_t) row * kDim + tid]);
                v0 = h2f(a.own.v_pool[(size_t) row * kDim + tid]);
            }
        } else {
            const long long page = (long long) a.donor.page_table[pg];
            valid = page >= 0;
            if (valid) {
                const long long row0 = (page * kKvHeads + 0) * ps + off;
                const long long row1 = (page * kKvHeads + 1) * ps + off;
                prod = q0 * h2f(a.donor.k_pool[(size_t) row0 * kDim + tid]) +
                       q1 * h2f(a.donor.k_pool[(size_t) row1 * kDim + tid]);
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
    const size_t off = (size_t) head * kDim + tid;
    a.out_own[off] = acc_own * inv;
    a.out_h0[off] = acc_h0 * inv;
    a.out_h1[off] = acc_h1 * inv;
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
    const int grp = head / kGroup;

    __shared__ float s_oh[2 * kDim];
    __shared__ float s_qn[kNope];
    __shared__ float s_prod[kDynRank];
    __shared__ float s_red[kWarps];

    if (tid < kDim) {
        s_oh[tid] = out_h0[(size_t) head * kDim + tid];
        s_oh[kDim + tid] = out_h1[(size_t) head * kDim + tid];
    }
    if (tid < kNope) s_qn[tid] = qcur[(size_t) head * kDim + kRot + tid];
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

    // o_lin for this thread's output dim (tid < 256 = kDim).
    const size_t mvcol = (size_t) grp * kDim + tid;
    float olin = 0.f;
    for (int k = 0; k < 2 * kDim; ++k)
        olin += s_oh[k] * w.mv_hi[(size_t) k * (2 * kDim) + mvcol];

    const size_t off = (size_t) head * kDim + tid;
    float val = out_own[off] + olin;
    if (has_dyno) {
        const float ol_rms = sqrtf(block_sum(olin * olin, s_red) / (float) kDim + 1e-6f);
        float dq = 0.f;
        for (int r = 0; r < kDynRank; ++r)
            dq += s_prod[r] * w.dyno_w2[((size_t) head * kDynRank + r) * kDim + tid];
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
    AttnArgs a;
    a.qcur = qcur;
    a.q_hi0 = q_hi0;
    a.q_hi1 = q_hi1;
    a.own = own;
    a.donor = donor;
    a.ids = ids;
    a.step = step;
    a.pos = pos;
    a.page_size = (int32_t) s.page_size;
    a.chunk_size = chunk_size;
    a.sink_tokens = sink_tokens;
    a.out_own = out_own;
    a.out_h0 = out_h0;
    a.out_h1 = out_h1;
    attn_kernel<<<kHeads, kThreads, 0, (cudaStream_t) stream>>>(a);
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
