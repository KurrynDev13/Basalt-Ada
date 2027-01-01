// Canonical binary32 activation for the latent 768 / 4096 gateless MXFP4 expert.
// A positive-coefficient rational truncation of Lambert's tanh continued fraction,
// with explicit operations and the same rounding on both processors.
#pragma once

#if defined(__CUDACC__)
#define BASALT_RELU2_HD __host__ __device__ __forceinline__
#else
#define BASALT_RELU2_HD inline
#endif

namespace basalt::kernels {
// Match the existing corrected Nano expert geometry, independently of placement.
BASALT_RELU2_HD bool mistral5_relu2_geometry(int up_type, long long width, long long hidden, float cap) {
    return up_type == 39 && width == 768 && hidden == 4096 && cap == 16.0f;
}

namespace relu2_detail {

// Keep the multiply and add separate, including in CUDA code compiled with contraction enabled.
BASALT_RELU2_HD float madd_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(__fmul_rn(a, b), c);
#elif defined(__FMA__) || defined(__aarch64__) || defined(_MSC_VER)
    volatile float product = a * b;
    return product + c;
#else
    return a * b + c;
#endif
}

// Do not replace the division with an approximate reciprocal in a CUDA build.
BASALT_RELU2_HD float div_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

BASALT_RELU2_HD float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

}  // namespace relu2_detail

// The continued fraction ends at 25; coefficients are normalized by the constant
// denominator and rounded once to binary32. The saturation at x/16 >= 9 changes
// the exact squared activation by less than 2e-5. No transcendental library call.
BASALT_RELU2_HD float mistral5_relu2(float u) {
    using namespace relu2_detail;
    if (u <= 0.0f) return 0.0f;
    if (u >= 144.0f) return 256.0f;
    const float t = mul_rn(u, 0x1p-4f);
    const float z = mul_rn(t, t);
    float p = 0x1.1cd3b0p-43f;
    p = madd_rn(p,z,0x1.1cc1e2p-31f);
    p = madd_rn(p,z,0x1.5aad62p-22f);
    p = madd_rn(p,z,0x1.15e22cp-14f);
    p = madd_rn(p,z,0x1.55ed4ep-8f);
    p = madd_rn(p,z,0x1.2c5f92p-3f);
    p = madd_rn(p,z,1.0f);
    float q = 0x1.94fcfep-37f;
    q = madd_rn(q,z,0x1.050710p-26f);
    q = madd_rn(q,z,0x1.5f02c0p-18f);
    q = madd_rn(q,z,0x1.5b5ab8p-11f);
    q = madd_rn(q,z,0x1.0531b8p-5f);
    q = madd_rn(q,z,0x1.eb851ep-2f);
    q = madd_rn(q,z,1.0f);
    const float r = mul_rn(u,div_rn(p,q));
    const float capped = r > 16.0f ? 16.0f : r;
    return mul_rn(capped,capped);
}

}  // namespace basalt::kernels

#undef BASALT_RELU2_HD
