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
| Vision tower matrices (layers, merger, adapter) | Q8_0 (int8 codes, an fp16 scale per 32 values), one rounding from BF16; the patch embedding stays BF16 |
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
- **Vision:** the encoder's matrices are Q8_0 in the pack and decoded to BF16 when a layer is staged on the card; the
  activations are BF16 with FP32 accumulation, so the products read BF16 values of the Q8_0 weights. The encoder's
  page-locked host copy (`host_bytes` in `vision.cpp`) is 1,777,876,992 B (1.656 GiB) for a Q8_0 pack and 3,341,893,632 B
  (3.112 GiB) for a pack made before the matrices were quantized, which still loads (its matrices are BF16 as stored). The
  device region a picture borrows rises from 0.853 GiB (BF16) to 0.878 GiB (Q8_0): the staging is still BF16 and the
  packed bytes are decoded through one raw buffer. Against one common float32 reference of the tower (the BF16 pack's
  weights), over three pictures: the BF16 pack's rows' cosine averages 0.9961 to 0.9986 and its relative L2 error is 0.036
  to 0.109; the Q8_0 pack's averages 0.9960 to 0.9972 and 0.068 to 0.086. The two packs' own rows differ by 0.081 to
  0.116 relative L2 and mean cosine 0.994 to 0.997. `tools/mistral5_vision_parity.py` scores a pack against `--ref-pack`'s
  weights and compares two runs' rows with `--pair`, so both packs are held against the same reference. Single rows of
  small norm sit lower than the mean. The answers to pictures are in [vision](../models/mistral5.md#vision). The quality
  suite scores text only and refuses a request with an image, so no KLD, top-1 or PPL number is quoted for the image
  path; the end-to-end check is the picture gate (`tools/mistral5_vision_gate.py`), which asks the same pictures of both
  packs and saves both answers for `--compare`.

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

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
