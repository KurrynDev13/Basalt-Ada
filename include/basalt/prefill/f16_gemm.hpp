// include/basalt/prefill/f16_gemm.hpp - the wide FP16 product of prompt processing on the FP16-accumulate tensor cores.
//
// Y[T, N] = X[T, K] . W[N, K]^T, X and W FP16.  An Ada GeForce runs m16n8k16 with an FP32 accumulator at half the rate it
// has with an FP16 one (RTX 4090: 165 against 330 TFLOPS), and cuBLAS's FP32-output products take the slow form.  Here
// the tensor cores accumulate kChain * 16 columns in FP16 and the block adds those partial sums in FP32.  A partial is
// rounded to 11 bits and the errors of K / 16 roundings average out, so a sum's relative error stays under that of the
// BF16 rounding its rows leave with (8 bits).  A partial past FP16's range makes the sum non-finite: the block then runs
// again with FP32 accumulators, so the range is FP32's.  The order of additions depends on K alone: a token's bits do not
// depend on how many rows share the launch.
#pragma once
#include <cstdint>

namespace basalt::prefill::f16 {
enum class Out { FP32, BF16 };
/// Whether the kernel takes these operands on the current device (below sm_90 only: later cards have no such gap).
bool supported(const uint16_t* X, const uint16_t* W, int64_t T, int64_t N, int64_t K);
/// Whether T x N makes enough blocks for the card: with fewer than 5/8 of a block an SM, cuBLAS ends sooner (RTX 4090,
/// N 320, K 10240: 0.037 against 0.189 ms at 512 tokens, the same at 4096).
bool pays(int64_t T, int64_t N);
/// Y rows are ldy values apart.  `force_fp32`: every block accumulates in FP32 (the reference form, for tests).
void gemm(const uint16_t* X, const uint16_t* W, void* Y, Out out, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream,
          bool force_fp32 = false);
}  // namespace basalt::prefill::f16
