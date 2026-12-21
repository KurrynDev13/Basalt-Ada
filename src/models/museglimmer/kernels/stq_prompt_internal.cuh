// Block-scaled MXFP8 prompt kernels behind the dense PAIR1 API.
#pragma once

#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_pair_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

/// Configures dynamic shared memory attributes for MXFP8 prompt kernels on the current device (before graph capture).
void stq_prompt_mxfp8_prepare_device();

/// Single-matrix MXFP8 prompt GEMM: y[M][ld_y] = (W * x)^T with fused output Hadamard-128 * svh epilogue.
void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st);

/// Fused gate + up + SwiGLU using MXFP8 (mxf8f6f4) in L2-friendly kStripRows strips.
void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
