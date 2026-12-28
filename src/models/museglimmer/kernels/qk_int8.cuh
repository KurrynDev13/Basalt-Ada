// src/models/museglimmer/kernels/qk_int8.cuh - attention scores against an int8 cache on the int8 tensor cores (mma m16n8k32 s8).
//
// The keys are int8 codes with a scale a group of kKvGroup dims, as the cache stores them. A query row is split a group at a time:
// q = sq (128 h + l), |128 h + l| <= 16319, h and l int8. The two products' integer sums are exact, and exact as fp32 numbers; a score is
// 128 H + L over the groups, each times sq and the key's scale in fp32. The query's rounding is a 1/32,638 of its group's
// largest value: finer than fp16's, so no score is further from the double than the fp16 products' two-term form leaves it.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::museglimmer {
namespace qk8 {

constexpr int kDims = kHeadDim, kGroups = kDims / kKvGroup, kSteps = kKvGroup / 32;   // k32 steps a group
static_assert(kGroups == 2 && kSteps == 2, "a head of two groups of two steps");

__device__ __forceinline__ void mma(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A warp's 16 query rows (this thread's rows g and g + 8: e = 0, 1) as A fragments.
struct Query {
    unsigned hi[kGroups][kSteps][4] = {}, lo[kGroups][kSteps][4] = {};
    float sq[2][kGroups] = {};   // a row's scale a group

    // `row(e)`: the fp32 row; t: the thread's column in its quad
    template <class Row> __device__ __forceinline__ void split(Row row, int t) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float* const q = row(e);
#pragma unroll
            for (int gr = 0; gr < kGroups; ++gr) {
                float4 v[kSteps][2];
                float mx = 0.f;
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const float4 x = v[ks][b] = *reinterpret_cast<const float4*>(q + gr * kKvGroup + ks * 32 + b * 16 + 4 * t);
                        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                sq[e][gr] = mx / 16319.f;
                const float inv = mx > 0.f ? 16319.f / mx : 0.f;
#pragma unroll
                for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const float x[4] = {v[ks][b].x, v[ks][b].y, v[ks][b].z, v[ks][b].w};
                        unsigned h4 = 0, l4 = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int n = min(16319, max(-16319, __float2int_rn(x[i] * inv))), h = (n + 64) >> 7;
                            h4 |= ((unsigned) h & 0xffu) << (8 * i), l4 |= ((unsigned) (n - 128 * h) & 0xffu) << (8 * i);
                        }
                        hi[gr][ks][2 * b + e] = h4, lo[gr][ks][2 * b + e] = l4;
                    }
            }
        }
    }

    // The rows' scores with 16 keys (codes `keys`, `stride` bytes a row, 16-byte aligned; scale(key, group) of this thread's keys) added to
    // s0 (keys 0 .. 7) and s1 (8 .. 15), laid out as an m16n8 accumulator.
    template <class Scale>
    __device__ __forceinline__ void scores(const uint8_t* keys, int stride, int lane, Scale scale, float (&s0)[4], float (&s1)[4]) const {
        const int t = lane & 3;
#pragma unroll
        for (int gr = 0; gr < kGroups; ++gr) {
            unsigned b[kSteps][4];
#pragma unroll
            for (int ks = 0; ks < kSteps; ++ks)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[ks][0]), "=r"(b[ks][1]), "=r"(b[ks][2]), "=r"(b[ks][3])
                             : "r"((unsigned) __cvta_generic_to_shared(keys + ((lane & 7) + ((lane >> 4) << 3)) * stride + gr * kKvGroup + ks * 32 +
                                                                       ((lane >> 3) & 1) * 16)));
            // a sum is below 2^20: on top of the bits of 1.5 * 2^23 it reads as that number plus the sum in fp32 (no conversion instruction)
            constexpr int kBits = 0x4b400000;
            int h0[4] = {kBits, kBits, kBits, kBits}, h1[4] = {kBits, kBits, kBits, kBits}, l0[4] = {kBits, kBits, kBits, kBits}, l1[4] = {kBits, kBits, kBits, kBits};
#pragma unroll
            for (int ks = 0; ks < kSteps; ++ks) mma(h0, hi[gr][ks], b[ks][0], b[ks][1]), mma(h1, hi[gr][ks], b[ks][2], b[ks][3]);
#pragma unroll
            for (int ks = 0; ks < kSteps; ++ks) mma(l0, lo[gr][ks], b[ks][0], b[ks][1]), mma(l1, lo[gr][ks], b[ks][2], b[ks][3]);
            const auto sum = [](int h, int l) { return fmaf(__int_as_float(h) - 12582912.f, 128.f, __int_as_float(l) - 12582912.f); };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = i >> 1, key = 2 * t + (i & 1);
                s0[i] = fmaf(sum(h0[i], l0[i]), sq[e][gr] * scale(key, gr), s0[i]);
                s1[i] = fmaf(sum(h1[i], l1[i]), sq[e][gr] * scale(key + 8, gr), s1[i]);
            }
        }
    }
};

}  // namespace qk8
}  // namespace basalt::models::museglimmer
