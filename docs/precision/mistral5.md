# Mistral 5 Nano precision

What the `mistral5` pack of Mistral 5 Nano Preview costs against the model as the vLLM reference runs it. The release is not
BF16: its routed experts are MXFP4, the format they were trained in, and no BF16 copy of them exists, so the pack's experts are
the release's own bits. The method is the [quality suite](quality-suite.md); the pack and its converter are in
[model file](../model-file/mistral5.md), the model in its [guide](../models/mistral5.md).

## Where each stage rounds

| Part | Format |
| --- | --- |
| Routed experts, and the MTP block's | MXFP4 (E2M1 codes, a power-of-two UE8M0 scale per 32 values), the release's nibbles and scales repacked bit for bit (ggml type 39); no gate matrix, an up and a down |
| Attention, shared experts, dense MLPs, the indexer's queries, the MTP input projection | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values) under the scales the release stores, rounded once from BF16 |
| DeltaProduct projections, output head | MXFP8 with the smallest power-of-two scale per 32 values that brings the largest magnitude within 448, rounded once from BF16 |
| Routers, latent projections, decay and beta projections, the indexer's keys and head weights, token embedding | BF16 as stored |
| Vision tower, merger, adapter | BF16 as stored |
| Norms, convolutions, residual logits, router biases, decay terms | F32 |
| DeltaProduct state | F32 |
| Attention cache | one FP8 (E4M3) row of 528 bytes and one indexer row of 132 bytes a position (the release's own FP8 rows); `--kv int8` stores the attention rows as int8 with the same scales |

Nothing is rounded twice: every MXFP8 tensor comes from the BF16 checkpoint in one step, and a pack holds one copy of each tensor.

- **Decode:** the MXFP8 projections and the routed experts on the card read 8-bit activations (q8_1: int8 codes with one
  scale per 32 values), quantized from the FP32 rows once a product; experts the CPU computes read the same q8_1 activations in
  the shared CPU kernels. The card and the CPU sum the same product in a different order, so a greedy reply can depend on which
  experts sit where.
- **Prompt:** the MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32
  values); the experts run grouped by expert on the int8 tensor cores against their MXFP4 bytes in place. A read of 32 rows or
  fewer runs as decode windows. A prompt chunk's DeltaProduct scan sums a row's dot products of the state in a different order from a window's scan (all of
  a row's dots together, the steps' coupling from the rows' inner products), so a prompt's states and a window's differ in the last
  FP32 bits; both are within 1e-6 of an FP64 reference.
- **Indexer:** the scores that choose each row's best 2,048 keys use the FP8 indexer keys the release specifies; the attention
  itself reads the FP8 key and value rows.
- **Drafting:** the MTP drafter only proposes; verify keeps what plain decoding would have produced, and the kernels' sums are in
  a fixed order per row, so a row's bits do not depend on the rows beside it. Greedy output is the same with drafting on or off
  and at any window width when the experts sit in the same places. A start with `--spec 0` loads no drafter, so its expert cache
  holds a different number of experts per layer than a drafting start, and the card and the CPU can round an expert differently.
  With `--route-tail-skip` this does not hold: what a decode window drops depends on all its rows, drafted ones included
  ([below](#route-tail-skip)).
- **Vision:** the encoder runs its BF16 weights with BF16 activations and FP32 accumulation. Against a float32 reference of the
  same tower on the CPU, the rows' cosine averages 0.993 to 0.9999 over a picture (relative L2 error 0.01 to 0.13, growing with
  the number of patches); the same tower run in BF16 in torch lands about twice as far from the float32 rows as the engine does.
  Single rows of small norm sit lower than the mean. The answers to pictures are in [vision](../models/mistral5.md#vision).

## Quality against the reference

The reference is the release in Mistral's vLLM fork (commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, torch 2.14.0 with CUDA 13.0,
mistral_common 2.0.0rc1), BF16 activations and KV cache, eager mode, one H200 NVL, from the checkpoint revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The suite's 417 conversations (687,743 tokens, 491,059 assistant rows) were generated
by greedy decoding with the model thinking: Mistral's template has no setting that turns thinking off, so the prompts ask for
reasoning effort `low`, and the assistant rows include the `[THINK]` blocks. Token caps are four times the other models', and 359
of the conversations ended on their own. Because of the thinking, these numbers are not directly comparable with other models'.

The pack scores through the decode path that serves requests (`--spec 0`), on one RTX 5090 with `--kv fp8` (the default):

| Kind | KLD mean |
| --- | ---: |
| chat | 0.0067 |
| multi-turn | 0.0065 |
| code | 0.0042 |
| reasoning | 0.0019 |
| tools | 0.0039 |
| long | 0.0100 |
| **all** | **0.00601 ± 0.00016** |

Over the whole suite: top-1 agreement **97.32%**, PPL ratio **1.0053**. The error bar is the conversation bootstrap of the
[suite](quality-suite.md#design). Most of the weights are the release's own bits, and what the pack rounds (MXFP8 under the release's block
scales) is the format the model was trained in.

`--kv int8` and a second card (`--gpu-mode peer`) are not scored here; the peer's experts are the same bits and compute on the
card in the same way as the main card's.

## Route tail skip

`--route-tail-skip [R]` (**changes output**, off by default, one card) drops an expert no GPU holds when no row of a decode
window ranks it among its top R ([what it does](quality.md#lossy-routing-flags)). On the same reference, assistant rows, the two
change columns paired with the flag off on the same rows (the off row is this comparison's own run):

| R | KLD mean | Top-1 | PPL ratio | KLD increase | Top-1 change, points | Entries dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 0.00605 ± 0.00016 | 97.32% | 1.0053 | | | 0 |
| 9 | 0.00658 ± 0.00017 | 97.19% | 1.0058 | +0.00055 ± 0.00004 | -0.13 ± 0.02 | 1.2% |
| 8 | 0.00748 ± 0.00019 | 97.04% | 1.0069 | +0.00142 ± 0.00005 | -0.28 ± 0.02 | 2.6% |
| 6 | 0.01071 ± 0.00028 | 96.49% | 1.0105 | +0.00465 ± 0.00016 | -0.83 ± 0.03 | 5.6% |
| 4 | 0.01793 ± 0.00051 | 95.57% | 1.0196 | +0.01187 ± 0.00042 | -1.75 ± 0.05 | 9.1% |
| 2 | 0.03959 ± 0.00124 | 93.67% | 1.0431 | +0.03354 ± 0.00121 | -3.65 ± 0.09 | 13.8% |

What is dropped depends on which experts the card holds and on how wide the windows are, so on the drafter and the context
length, not only on R. The suite scores without a drafter; serving runs with one, at R = 4, dropped 13.4% to 14.1% of all
entries against 9.1% here, so the cost there can be higher than this table's. The R = 9 row, the flag alone, is a later run
against its own flag-off arm (mean KLD 0.00603).

A card that holds fewer experts drops far more at the same R, and loses far more for it. On an 8 GB card, which holds 18 of
512 experts a layer (the table's card held 189), a slice of 21 conversations (26,133 rows) scored mean KLD 0.0054 with the
flag off, 0.0103 at R = 8, 0.024 at R = 6 and 0.057 at R = 4, dropping 8%, 18% and 30% of all entries, for a decode gain of
1.06x, 1.17x and 1.24x. That build also had a change to prompt reads that is not in this version; reads are never filtered.
The table's card held to 173 a layer (`--expert-cache 5017`) loses a little more at each R: against 0.0060 off, mean KLD 0.0077,
0.0112 and 0.0194 at R = 8, 6 and 4, top-1 -0.32, -0.90 and -1.91 points, dropping 2.9%, 6.3% and 10.0%.

Decode against the flag off (`basalt-bench -t conv,struct,prose -r 2 --seed 1`, which drafts; 191 of 512 experts a layer on the
card; each setting run twice in mirrored order):

| R | conv | struct | prose | Entries dropped |
| --- | ---: | ---: | ---: | ---: |
| 9 | 1.04x | 0.99x | 1.01x | 1.1% |
| 8 | 1.08x | 1.01x | 1.03x | 2.6% |
| 6 | 1.16x | 1.02x | 1.09x | 6.0% |
| 4 | 1.27x | 1.05x | 1.14x | 11.0% |
| 2 | 1.30x | 1.11x | 1.17x | 18.5% |

R = 9, the flag alone, gains nothing to speak of. Prompt reads are unchanged (timed at R = 4).

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
