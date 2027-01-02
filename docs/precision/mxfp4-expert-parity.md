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
The measured quality, throughput and replay results are presented below. It is not a guarantee of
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

Canonical execution constrains optimizations that would otherwise be chosen
for throughput. Its cost is measured below, rather than imposed on users
who do not need this mode.

### Qualification protocol

- Baseline: v0.12.0-ada.4, commit `ae4b8b5964920cb0d6b2d8c9796136f43f2e7f2f`.
- Candidate: commit `c96fd97fbb6f8957a9b16363698808cc7b6e8b5a`.
- Model: NemoChonk Nano 95B-A7B Preview, MXFP4.
- Hardware: RTX 4090 (250 W limit), Core i9-14900KF (150 W limit), 96 GB RAM.
- Build: Release, CUDA architecture 89, CUDA toolkit 13.1.
- Context: 33,792 tokens, FP8 KV, one slot, 23 CPU pool workers.
- Frozen placement: `--diag-tier-vram 100 --diag-tier-ram 512`.
- All three configurations use `--reproducible` and `--spec 0`.

| Configuration | Revision | Expert parity |
| --- | --- | --- |
| A | Baseline | Original arithmetic |
| B | Candidate | Disabled |
| C | Candidate | Enabled |

The official quality suite covers 417 conversations and 491,059 assistant
positions. Statistical uncertainty is estimated using 2,000 conversation
bootstrap resamples. Placement, input data and reference are identical
across the three configurations.

The reference is the published Mistral 5 Nano assistant quality-suite
reference, dataset revision `0213ca223ffee2d55c5059f597eb51868a8d8585`.

### Quality results

| Metric | A | B | C |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.00602888 | 0.00602888 | 0.00599954 |
| Top-1 agreement (%) | 97.31987 | 97.31987 | 97.29951 |
| Perplexity | 1.28445907 | 1.28445907 | 1.28452970 |
| PPL/reference | 1.00538309 | 1.00538309 | 1.00543838 |

With expert parity disabled, all 417 raw conversation score files are
byte-for-byte identical to the baseline. All paired quality differences
and their paired bootstrap standard errors are zero.

With expert parity enabled:

| Paired difference (C minus A) | Value | Bootstrap standard error |
| --- | ---: | ---: |
| Mean KLD | -0.00002934 | 0.00002209 |
| Top-1 agreement (percentage points) | -0.02036 | 0.01858 |
| PPL/reference | +0.00005528 | 0.00011357 |

The paired perplexity ratio C/A is 1.00005499, with a 95% bootstrap
percentile interval of [0.99983377, 1.00027288].

No statistically significant quality difference is detected on these
metrics. This is not a proof of universal numerical equivalence.
The scorer uses its standard top-K and leftover-bucket approximation;
all assistant positions are included in the perplexity measurement.

### Throughput results

The following measurements use the same RTX 4090 at a 250 W limit.
Each candidate configuration is bracketed by baseline runs (ABBA and ACCA).
Values are mean tokens/s over the two runs of each arm.

| Workload | A (ABBA) | B | B vs A | A (ACCA) | C | C vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill 2,048 | 1083.96 | 1082.73 | -0.11% | 1084.89 | 1084.93 | +0.00% |
| Prefill 16,384 | 6906.20 | 6881.50 | -0.36% | 6870.34 | 6899.05 | +0.42% |
| Conversation | 112.04 | 112.08 | +0.04% | 111.74 | 104.09 | -6.85% |
| Prose | 136.86 | 137.19 | +0.24% | 136.65 | 126.10 | -7.72% |
| Structured | 94.63 | 94.70 | +0.07% | 94.44 | 89.76 | -4.95% |

With parity disabled, throughput is effectively unchanged in this
configuration. The observed variations are small.

With canonical parity enabled, the measured decode throughput cost
ranges from 4.95% to 7.72%, while the measured prefill throughput remains
close to the baseline.

These are configuration-specific diagnostic results, not peak throughput
claims or guarantees for other hardware and placements.

### Numerical parity and replay

Real-expert and synthetic-expert CPU/GPU parity tests passed.
A separate greedy replay test of the candidate, using MTP drafting
(`--spec 4`), INT8 KV and automatic expert placement, produced
identical answer and reasoning hashes in four cold/warm executions.

This supports repeatability in the tested configuration, not a guarantee
of bitwise identity across arbitrary hardware, models or sampling modes.

### Qualification continuity

After a host shutdown, the completed baseline quality scores were retained
and the candidate quality runs were performed in full. All eight throughput
runs completed. A subsequent thermal protection event interrupted only
offline statistical analysis; the paired statistics were then completed
from the preserved raw scores without rerunning inference.

### Conclusion

The default expert arithmetic is preserved. Users who need repeatable
greedy inference can explicitly opt in to aligned arithmetic and
canonical execution, accepting its measured throughput cost.

See the [quality suite](quality-suite.md) for the measurement methodology.
