# MXFP4 expert parity

## Motivation

In a mixture-of-experts model, CPU and GPU execution paths may use
different rounding and reduction orders. Moving an expert between
devices can therefore change its output and, ultimately, greedy decoding.

This matters for regression testing, inference debugging, deployment
validation and users who prefer repeatable results over maximum throughput.

MXFP4 expert parity is an opt-in feature. It is not a requirement for
normal inference and does not change the default expert arithmetic.

## Execution modes

| Options | Expert execution |
| --- | --- |
| Neither option | Original arithmetic and execution paths |
| `--mxfp4-expert-parity` | Aligned expert arithmetic, usual window execution |
| `--mxfp4-expert-parity --reproducible` | Aligned arithmetic and canonical expert execution |

`--reproducible` can also be used independently, with its existing
model-specific behavior described in [placement](../configuration/placement.md).

## Arithmetic and canonical execution

`--mxfp4-expert-parity` is off by default. It selects the CUDA-ordered CPU up projection and the common
ReLU2 activation for the supported 768 x 4096 MXFP4 experts on one card with an AVX2 CPU. Where the
column-major sparse down layout is available, the CPU down projection uses Q8 activation codes and the
GPU reduction order instead of the original FP32 sparse path. Other down layouts retain their arithmetic;
the startup log reports how many layers use the aligned sparse down path.

With `--reproducible`, the same option additionally selects one activation row per CPU job, fixed groups
of routing choices per token on the GPU, and the standard router projection. Prompt lookup is disabled;
MTP drafting remains available through `--spec`. This combined mode requires one GPU, one slot, the Nano
geometry and lossless RAM/VRAM placement, with aligned sparse down on every loaded expert layer.
Disk checkpoints from different expert arithmetic modes are not interchangeable.

The combined mode is intended for greedy replay under the same model, placement, prompt and sampling settings.
The paired quality, throughput and end-to-end replay results for this mode are pending. It is not a guarantee of
bitwise identity across arbitrary hardware, prompt paths or request settings. With both options omitted, the
original arithmetic and execution paths are used; enabling parity alone retains the usual window execution.

## Supported models

The current implementation targets the supported gateless MXFP4 experts
of [Mistral 5 Nano](mistral5.md), with 768 x 4096 expert dimensions,
activation cap 16 and MXFP4 up and down weights.

The underlying arithmetic alignment approach may be useful for other
MXFP4 mixture-of-experts architectures. Supporting another model requires
checking its geometry, activation, quantization, routing and execution
paths, followed by numerical and end-to-end validation.

Support for other models is not implied by this option.

## Quality and performance tradeoff

Canonical execution constrains optimizations that would otherwise be
chosen for throughput. Its cost must be measured rather than assumed.

The comparative qualification distinguishes three configurations:

- A: unmodified baseline.
- B: candidate with expert parity disabled.
- C: candidate with expert parity and reproducible execution enabled.

Paired quality-suite results and interleaved throughput measurements
are pending. No quantitative quality or performance claim is made here
until the qualification is complete.

The objective is to preserve default behavior while allowing users
who need repeatable inference to explicitly select the tradeoff.

See the [quality suite](quality-suite.md) for the measurement methodology.
