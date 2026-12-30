// src/kernels/cuda/iq_kernels_tq1g.cuh - the Loyal Puli 1.5 ternary format (ggml type 144, block_tq1_g): the
// per-entry dot (vec_dot_tq1_g_q8_1), the decode-once Split (SplitTq1G) and the flat dequantizer (dq_tq1_g).  The
// format is glimmer-ternary-v1 (LoyalAI/Loyal-Puli-1.5-30B): a 256-value super-block holding 256 trits packed five
// to a byte in TQ1_0's order, one 2-bit gain index per 16 weights (0.62 / 0.86 / 1.12 / 1.48) and one 8-bit log
// scale per 128 weights, 2^((s - 128) / 24).  A weight is trit * gain * scale, trit in {-1, 0, +1}.  The 512-point
// Hadamard rotation and the per-channel / per-row factors are the museglimmer graph's (models/museglimmer/tq1g.hpp),
// not the block's.
#pragma once

#include "iq_kernels_vecdot.cuh"
#include "tq1g_block.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// A chunk's dot with its 16 int8 activations: the trits are dp4a operands (0 stays 0, +-1 stays +-1).
__device__ __forceinline__ int tq1_g_chunk_dot(const int (&w)[4], const int8_t* qs) {
    const int* a = (const int*) qs;
    int s = 0;
    s = ggml_cuda_dp4a(w[0], a[0], s);
    s = ggml_cuda_dp4a(w[1], a[1], s);
    s = ggml_cuda_dp4a(w[2], a[2], s);
    s = ggml_cuda_dp4a(w[3], a[3], s);
    return s;
}

// One call of Fmt<144> (ipb = 8 a super-block, step = 1): iqs is the call index 0..7, 32 values = two 16-weight
// chunks = one q8_1 block.  Each chunk carries its own gain and its half's log scale.  The call's two chunks are 2 iqs
// and 2 iqs + 1, whose log-scale byte (c >> 3) is the same one, so the scale is decoded once for both.  The final sum
// is the Split path's expression exactly ((float) s0 * a0 + (float) s1 * a1, then the block scale), so the two paths
// round identically.
__device__ __forceinline__ float vec_dot_tq1_g_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_tq1_g* b = (const block_tq1_g*) vbq + kbx;
    const block_q8_1* y = bq8_1 + iqs;
    const float s = tq1_g_scale(b->s[iqs >> 2]);
    int sumi[2];
    float a[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = 2 * iqs + h;
        int w[4];
        tq1_g_chunk(b, c, w);
        sumi[h] = tq1_g_chunk_dot(w, y->qs + 16 * h);
        a[h] = tq1_g_gain((b->g[c >> 2] >> (2 * (c & 3))) & 3) * s;
    }
    return __low2float(y->ds) * ((float) sumi[0] * a[0] + (float) sumi[1] * a[1]);
}

// The decode-once Split: a call's trits, gains and scales read once, applied to every column with the arithmetic of
// vec_dot_tq1_g_q8_1.
struct SplitTq1G {
    struct W { int t[8]; float a[2]; };   // t[0..3]: chunk 2 iqs, t[4..7]: chunk 2 iqs + 1; a[h]: gain * scale
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_tq1_g* b = (const block_tq1_g*) vbq + kbx;
        W r;
        // the pair's two chunks share one log-scale byte (c >> 3 is iqs >> 2 for both: c = 2 iqs, 2 iqs + 1)
        const float s = tq1_g_scale(b->s[iqs >> 2]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = 2 * iqs + h;
            int w[4];
            tq1_g_chunk(b, c, w);
#pragma unroll
            for (int k = 0; k < 4; ++k) r.t[4 * h + k] = w[k];
            r.a[h] = tq1_g_gain((b->g[c >> 2] >> (2 * (c & 3))) & 3) * s;
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* y = bq8_1 + iqs;
        const int a0[4] = {r.t[0], r.t[1], r.t[2], r.t[3]};
        const int a1[4] = {r.t[4], r.t[5], r.t[6], r.t[7]};
        const int s0 = tq1_g_chunk_dot(a0, y->qs + 0);
        const int s1 = tq1_g_chunk_dot(a1, y->qs + 16);
        return __low2float(y->ds) * ((float) s0 * r.a[0] + (float) s1 * r.a[1]);
    }
};

// The flat dequantizer: superblock `ibs` is 256 values; thread tid (0..31) writes 8 values (half a 16-weight chunk).
template<typename dst_t>
__device__ void dq_tq1_g(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_tq1_g* b = (const block_tq1_g*) vx + ibs;
    const int c = tid >> 1, h = tid & 1;   // chunk 0..15, its half (8 weights)
    int w[4];
    tq1_g_chunk(b, c, w);
    const float a = tq1_g_gain((b->g[c >> 2] >> (2 * (c & 3))) & 3) * tq1_g_scale(b->s[c >> 3]);
    const int w0 = w[2 * h + 0], w1 = w[2 * h + 1];
    dst_t* y = yy + tid * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j] = (dst_t) ((float) (int8_t) (w0 >> (8 * j)) * a);
        y[j + 4] = (dst_t) ((float) (int8_t) (w1 >> (8 * j)) * a);
    }
}

}  // namespace
}  // namespace basalt::kernels
