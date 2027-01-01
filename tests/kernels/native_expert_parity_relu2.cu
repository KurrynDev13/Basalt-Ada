// FP32 observation of the original and canonical Nano activations, for the parity test only.
#include <cuda_runtime.h>
#include "basalt/kernels/mistral5_relu2.hpp"

namespace native_expert_parity_test {
namespace {

template<bool CANONICAL>
__global__ void nmx_relu2_eval(const float* x, float* y, int n) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    if constexpr (CANONICAL) {
        y[i] = basalt::kernels::mistral5_relu2(x[i]);
    } else {
        const float r = x[i] <= 0.0f ? 0.0f : fmaxf(16.0f * tanhf(x[i] / 16.0f), 0.0f);
        y[i] = __fmul_rn(r,r);
    }
}

}  // namespace

// Both kernels use the same launch geometry and write the unquantized output.
cudaError_t nmx_relu2_eval_gpu(const float* x, float* y, int n, bool canonical, cudaStream_t s) {
    if (canonical) nmx_relu2_eval<true><<<(n+255)/256,256,0,s>>>(x,y,n);
    else nmx_relu2_eval<false><<<(n+255)/256,256,0,s>>>(x,y,n);
    return cudaGetLastError();
}
}
