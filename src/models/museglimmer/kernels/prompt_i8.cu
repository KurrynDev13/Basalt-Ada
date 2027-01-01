// src/models/museglimmer/kernels/prompt_i8.cu - the int8 forms of a prompt chunk's weights and gated rows (prompt_i8.hpp).
#include "basalt/models/museglimmer/prompt_i8.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/silu.cuh"
#include "basalt/log.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::models::museglimmer {

namespace i8 = basalt::prefill::i8;

namespace {
void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    basalt::log::error("basalt museglimmer", "%s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

// Twice the magnitude of an E2M1 code, with the sign bit already removed.
__device__ __forceinline__ float e2m1x2(unsigned c) {
    return (float) ((0xC8643210u >> (4 * c)) & 15u);
}

// A group shares one multiplier. Round its seven nonzero magnitudes once, then select four
// bytes at a time. Unused magnitudes can exceed a byte, so mask each table entry separately.
__device__ __forceinline__ uint4 group_codes(uint2 c, float f) {
    const auto q = [=](float v) { return (unsigned) __float2int_rn(v * f) & 0xffu; };
    const unsigned lo = (q(1.f) << 8) | (q(2.f) << 16) | (q(3.f) << 24);
    const unsigned hi = q(4.f) | (q(6.f) << 8) | (q(8.f) << 16) | (q(12.f) << 24);
    const auto pack = [=](unsigned h) {
        const unsigned a = __byte_perm(lo, hi, h & 0x7777u);
        // Each selected magnitude is at most 127. The high bits prevent a borrow between bytes.
        const unsigned neg = (0x80808080u - a) ^ 0x80808080u;
        return __byte_perm(a, neg, 0x3210u | ((h & 0x8888u) >> 1));
    };
    return make_uint4(pack(c.x), pack(c.x >> 16), pack(c.y), pack(c.y >> 16));
}

// A block owns one row. When the groups fit one per thread, retain them across the reduction.
template <int NT, bool Single>
__device__ __forceinline__ void planes_to_i8_row(int64_t r, const uint8_t* __restrict__ w, const float* __restrict__ ts,
                                               int64_t rows, int64_t K, int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[NT / 32];
    const int tid = threadIdx.x;
    const int groups = Single ? 1 : ((int) (K / 16) + NT - 1 - tid) / NT;
    const uint8_t* const row = w + r * (K / 2);
    const uint8_t* const gs = w + kernels::nvfp4p::scale_offset(rows, K);
    const auto scale_of = [&](int g) { return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) gs[kernels::nvfp4p::scale_index(r, g, K)], __NV_E4M3))); };
    const auto group = [&](int g) { return reinterpret_cast<const uint2*>(row)[g]; };
    uint2 c{};
    float m = 0.f, scale = 0.f;
    for (int j = 0; j < groups; ++j) {
        const int g = tid + j * NT;
        c = group(g);
        scale = scale_of(g);
        unsigned top = 0;   // the largest magnitude code: they order as the values
#pragma unroll
        for (int k = 0; k < 8; ++k) top = max(top, max((c.x >> (4 * k)) & 7u, (c.y >> (4 * k)) & 7u));
        m = fmaxf(m, e2m1x2(top) * scale);
    }
    m = i8::block_amax<NT>(m, red);
    const float inv = i8::row_inv(m);
    for (int j = 0; j < groups; ++j) {
        const int g = tid + j * NT;
        if constexpr (!Single) {
            c = group(g);
            scale = scale_of(g);
        }
        *reinterpret_cast<uint4*>(codes + r * K + g * 16) = group_codes(c, scale * inv);
    }
    if (threadIdx.x == 0) scales[r] = m * 0.5f / 127.f * *ts;   // (the codes were doubled)
}

template <int NT, bool Single>
__global__ void __launch_bounds__(NT) planes_to_i8_kernel(const uint8_t* __restrict__ w, const float* __restrict__ ts, int64_t rows,
                                                           int64_t K, int8_t* __restrict__ codes, float* __restrict__ scales) {
    planes_to_i8_row<NT, Single>(blockIdx.x, w, ts, rows, K, codes, scales);
}

// Keep a row's gated values in registers when its width permits an exact partition.
template <int NT, int V>
__device__ __forceinline__ void swiglu_i8_row(int64_t r, const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                                            int8_t* __restrict__ codes, float* __restrict__ scales, int64_t width) {
    __shared__ float red[NT / 32];
    const auto at = [&](int64_t i) -> float2 {
        const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + r * width + i));
        const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u + r * width + i));
        return make_float2(kernels::silu_quotient(gv.x) * uv.x, kernels::silu_quotient(gv.y) * uv.y);
    };
    if constexpr (V > 0) {
        static_assert(V % 4 == 0);
        float4 v[V / 4];
        float m = 0.f;
#pragma unroll
        for (int j = 0; j < V / 4; ++j) {
            const int i = 4 * (threadIdx.x + j * NT);
            const float2 a = at(i), b = at(i + 2);
            v[j] = make_float4(a.x, a.y, b.x, b.y);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        }
        m = i8::block_amax<NT>(m, red);
        const float inv = i8::row_inv(m);
#pragma unroll
        for (int j = 0; j < V / 4; ++j)
            i8::codes4(codes + r * width + 4 * (threadIdx.x + j * NT), v[j].x, v[j].y, v[j].z, v[j].w, inv);
        if (threadIdx.x == 0) scales[r] = i8::row_scale(m);
        return;
    }
    float m = 0.f;
    for (int64_t i = 2 * threadIdx.x; i < width; i += 2 * blockDim.x) {
        const float2 v = at(i);
        m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    m = i8::block_amax<NT>(m, red);
    const float inv = i8::row_inv(m);
    for (int64_t i = 4 * threadIdx.x; i < width; i += 4 * blockDim.x) {
        const float2 a = at(i), b = at(i + 2);
        i8::codes4(codes + r * width + i, a.x, a.y, b.x, b.y, inv);
    }
    if (threadIdx.x == 0) scales[r] = i8::row_scale(m);
}

template <int NT, int V>
__global__ void __launch_bounds__(NT) swiglu_i8_kernel(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                                                        int8_t* __restrict__ codes, float* __restrict__ scales, int64_t width) {
    swiglu_i8_row<NT, V>(blockIdx.x, g, u, codes, scales, width);
}
}  // namespace

bool prompt_i8() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major == 8;
}

void planes_to_i8(const void* w, const float* tensor_scale, int64_t rows, int64_t K, int8_t* codes, float* scales, void* stream) {
    const auto* p = static_cast<const uint8_t*>(w);
    const auto st = (cudaStream_t) stream;
    constexpr int out_groups = 4096 / 16, hidden_groups = 6656 / 16;
    if (K == 16 * out_groups)
        planes_to_i8_kernel<out_groups, true><<<(unsigned) rows, out_groups, 0, st>>>(p, tensor_scale, rows, K, codes, scales);
    else if (K == 16 * hidden_groups)
        planes_to_i8_kernel<hidden_groups, true><<<(unsigned) rows, hidden_groups, 0, st>>>(p, tensor_scale, rows, K, codes, scales);
    else
        planes_to_i8_kernel<256, false><<<(unsigned) rows, 256, 0, st>>>(p, tensor_scale, rows, K, codes, scales);
    ck("the weights' int8 rows");
}

void swiglu_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, int64_t width, void* stream) {
    const auto* gate = reinterpret_cast<const __nv_bfloat16*>(g);
    const auto* up = reinterpret_cast<const __nv_bfloat16*>(u);
    auto* out = static_cast<int8_t*>(plane);
    float* scales = i8::plane_scales(plane, n, width);
    const auto st = (cudaStream_t) stream;
    constexpr int nt = 832, v = 24;
    if (width == nt * v) swiglu_i8_kernel<nt, v><<<(unsigned) n, nt, 0, st>>>(gate, up, out, scales, width);
    else swiglu_i8_kernel<256, 0><<<(unsigned) n, 256, 0, st>>>(gate, up, out, scales, width);
    ck("the gated rows");
}

}  // namespace basalt::models::museglimmer
