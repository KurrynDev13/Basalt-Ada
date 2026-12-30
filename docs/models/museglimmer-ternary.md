# Muse Glimmer 1.5 ternary packs (Loyal Puli 1.5)

LoyalAI/Loyal-Puli-1.5-30B is a `glimmer-ternary-v1` release of Muse Glimmer 1.5 30B whose text projections are
ternary. Guide: [Muse Glimmer 1.5](museglimmer.md). Pack: [model file](../model-file/museglimmer.md).

## Pack

`python3 tools/convert/convert.py --checkpoint LOYAL_PULI_DIR --out Loyal-Puli-1.5-30B.basalt` builds a text-only pack from
LoyalAI/Loyal-Puli-1.5-30B: 7.43 GB (6.91 GiB) with no vision tower and no drafter. All six projection matrices of
every layer (query, attention gate, output, the three MLP projections) stay ternary as ggml type 144 (`TQ1_G`: 256
values in 58 bytes, 1.81 bpw — base-3 trits five to a byte in TQ1_0's digit order, a 2-bit gain index per 16 weights
from {0.62, 0.86, 1.12, 1.48} and an 8-bit log scale per 128 weights, `2^((s - 128) / 24)`). Each ternary matrix is
stored as `diag(out_scale) · M · H512 · diag(in_scale)`: the graph scales the activation by the release's
per-input-channel factor (`<name>.in_scale`), rotates it by the normalized 512-point Sylvester-Hadamard transform,
multiplies the blocks and scales the rows by the release's per-row factor (`<name>.out_scale`). The key and value
projections are Q8_0, and the embedding and output head Q4_0, their rotation and per-input-channel factor baked into
the weights at conversion (so the graph runs them plain: no rotation, no scale). The release is text only: no `v.*`
tower of its own. The pack is `native_gguf`, so it starts at `--spec 0` even with `--drafter DIR`: the [Drafter](#drafter)
section states the `--spec N` that turns drafting on.

```sh
bin/basalt serve Loyal-Puli-1.5-30B.basalt --kv nvfp4 --max-context 450000 --vram-reserve-mib 128
```

The pack's `museglimmer.context_length` is the config's `max_position_embeddings` (1,048,576). At 6.88 GiB of weights it
leaves room for the nvfp4 KV pool to 450K on a 12 GB card.

## Arithmetic

- **TQ1_G (type 144):** decode runs the blocks on q8_1 activations through the decode-once Split: a pass decodes its
  ternary block once and applies it to every column it takes (8, 16 or 32), and a warp holds two or three rows so one
  activation read serves them all (one column and under 1,024 rows take the plain multi kernels). A column's bits do not
  depend on the pass width or the row group. The rotation and the two scales are three kernels beside the product:
  `tq1g_rot` (bf16 or fp32 rows, 512-point Sylvester-Hadamard in shared memory, one block a row block),
  `quantize_q8_1_rows`, then the product, then `tq1g_row_scale`. Prompt products run W8A8 on the int8 tensor cores
  where the card has them (compute capability 8.x, widths multiples of 128): `tq1g_to_i8` decodes a chunk's ternary
  matrix to int8 rows (each row's scale is its largest magnitude / 127 with `out_scale` folded in, so no `tq1g_row_scale`
  pass follows, and a trit's code is its factor's rounded code times -1, 0 or +1) and the rotated activation is rounded to
  int8 rows for one int8 GEMM.

A decode token reads every ternary matrix through the TQ1_G mat-vec and the Q4_0 head through the plain Q4_0 mat-vec.
On cards with the int8 tensor cores (compute capability 8.x) the prompt products run W8A8 instead, and decode and the
greedy tokens stay as they are. The TQ1_G parity test is `museglimmer_tq1g_parity`; the per-step bench is
`museglimmer_tq1g_bench`, whose head is the converter's Q4_0 one.

## Drafter

`--drafter DIR` adds the matching DFlash 2 drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant): its NVFP4
projections as ggml NVFP4 blocks (type 40), the convolutions, norms and selector BF16, 1.74 GiB. The pack is
`native_gguf`, so it starts at `--spec 0` even with the drafter: an explicit `--spec N` turns drafting on only for
N >= 2 (`--spec 1` leaves it off). The sampled output is the same at every drafting width, and the greedy tokens are
those `--spec 0` writes (its window checks the drafts against the target).

A pack without the drafter (the text-only one) still takes an explicit `--spec N` when either lookup is on:
`--suffix-draft N` (the default 3) or `--ngram-draft N`: the window verifies prompt-lookup copies instead of drafter
proposals (greedy requests only), with no drafter rings or weights on the card. `--suffix-draft 0` with
`--ngram-draft 0` turns that window off with `--spec N`.

`--ngram-draft N` (off by default) adds an n-gram pool beside the suffix lookup: it hashes the last N tokens of context
and proposes the tokens that followed that window in one flat table of 16 MiB of host RAM shared by every slot, chained
up to 32 tokens. It opens the same lookup window on its own (it needs no `--suffix-draft`), competes with the suffix
lookup through the draft policy, and runs beside a pack drafter.

## Vision

`--vision-from FILE` (with `--vision-quant mxfp8|i8|bf16`, `mxfp8` by default on this route) adds the Muse Glimmer 1.5
vision tower from a clip mmproj GGUF (`clip.vision.projector_type muse-glimmer-1.5`): 50 layers of a 1,536-wide ViT (16
heads of 96, 8,960-wide MLP, 14-pixel patches merged 2 × 2 over two frames, a 32 × 32 position table), its 4,096-wide
adapter and the projection to 6,656. `mxfp8` stores the attention projections and `ffn_down` as MXFP8 (type 46: an E8M0
scale per 32 values, E4M3 codes), `ffn_up` as the release's NVFP4_PLANES (type 45) with its tensor scale, and the small
tensors BF16: 1.61 GiB, staged in page-locked RAM and read over the bus while an image is encoded. `i8` stores every
layer matrix as int8 rows with one FP32 scale a row (type 47): 1.86 GiB. `bf16` stores every tower matrix as BF16
(3.58 GiB) and is the pack the parity tool holds the other towers' rows against. The projector's interleaved rotary
pairs are put back in the release's order for the query and key rows of `attn_qkv` (the value half of its bias stays as
stored).
