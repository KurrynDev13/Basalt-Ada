# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)): 95B parameters, about 7B active a token, text and images. Runs with the same command as any
model: `basalt serve PACK`. What it supports next to the others: [models](index.md).

## Build the Ada preview

Start in a new directory. On Windows use a Visual Studio developer shell and run
`.venv\Scripts\python.exe` in place of `python3` in the conversion examples below.

```sh
git clone --branch mistral5-ada-gguf https://github.com/KurrynDev13/Basalt-Ada.git
cd Basalt-Ada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build --target basalt
bin/basalt doctor
```

The all-model build includes Nano alongside the other architectures. For a smaller build,
`-DBASALT_MODELS=mistral5` builds only Nano. See the [support table](../../README.md#mistral-5-nano-preview-on-ada)
for the validation status of each input. Start with [AtomicChat IQ2_S](#atomicchat-gguf) to use the tested GGUF path.

## Pack

Built from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## AtomicChat GGUF

Use the first shard of a [NemoChonk GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF).
Keep split shards together. Put Mistral's `params.json` and `tekken.json` in the directory given to `--hf-dir`.
The text GGUF omits the draft head and vision encoder. Add the original-format
[`mtp.safetensors` and `vision.safetensors`](https://huggingface.co/jdmsadfS/Mistral-5-Nano-95B-A7B-Preview-MXFP4-Basalt/tree/80e7f77cfce237a2efff00a18697c771a36860c9/optional)
there, or use the consolidated release as that directory. The vision file includes the patch merger and projector.
With `--no-vision` the standalone MTP file suffices alongside the two JSON files.

```sh
python3 tools/convert/convert.py --gguf NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_S.gguf \
  --hf-dir ./Mistral-5-Nano-Preview --out models/NemoChonk-IQ2_S.basalt --workers 3
bin/basalt serve models/NemoChonk-IQ2_S.basalt --spec 4 --vision dynamic
```

The converter checks the layer pattern, tensor shapes and complete vocabulary. It uses each tensor's type for
IQ1_S, IQ2_XXS, IQ2_S, IQ2_M, Q3_K_M, Q4_K_M and MXFP4_MOE. IQ2_S has IQ2_XS up rows, IQ3_S down rows
in the first two expert layers and IQ2_XS down rows elsewhere. The registry reports the dominant expert type.
The MTP block keeps its own MXFP4 experts. The output file includes every component needed for serving.

The IQ2_S pack with MTP and vision occupies 35.23 GiB. On a 12 GiB card with 31 GiB of system memory,
the file tier was needed at 4,096 tokens. Short prompts, a 459-token staged prompt, draft windows of
one through four tokens and 112 × 112 image inputs were exercised on one GPU. The other GGUF variants
have conversion tests with synthetic expert rows. Their full packs have not been run.

## Precision

GGUF routed expert blocks are interleaved byte for byte. The converter restores head-major GDP updates, reconstructs
residual and decay logits, and rounds dequantized dense weights to the same destination types as the release pack.
The original dense BF16 values cannot be recovered from the GGUF. The edited checkpoint and the extra rounding
both affect results. No paired quality score against the original checkpoint is available.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- Short prompts use decode windows. Longer prompts use chunks of up to 16,384 rows when staging fits.
  With IQ and K-quant base layers the switch depends on the bytes off the card and recent window time.
  Reproducible and frozen-tier runs keep the fixed 320-row cutoff for these layers. If a minimum chunk
  cannot fit, the engine chooses windows before advancing the recurrent state.
- IQ and K-quant prompt products group the routed rows by expert, using resident copies directly and
  staging the rest in two buffers of up to 32 experts each. A group holds at most 1,024 routes.
  MXFP4 experts use W4A8 products with exact E2M1 to E4M3 widening. GPU decode uses q8_1 activations.
- Decode uses windows of up to 16 rows. The projections read their weights once per window. The engine groups
  rows by expert and partitions each row's attention keys into chunks before merging the results.

## Memory

The projections, the head and the caches sit on the main card; the embedding stays in RAM. The shared expert tier places experts across VRAM,
host memory and, when necessary, a file mapping. Reading active experts from disk can dominate latency.
Vision keeps the shared weights and two layers of pinned buffers in RAM (about 0.27 GiB). Each encode
reads the layers again from the pack. Vision and prompt processing borrow GPU space from the same
pool of temporary expert copies. Actual context capacity depends on placement and available memory.

- **Decode:** the card computes the experts it holds from a table of their copies; rows routed to the others go to the
  CPU pool through mapped memory while the card computes its own. Experts a conversation keeps routing to are copied to
  the card in place of the ones it stopped using.
- Placement budgets for up to 4,096 prompt rows with IQ and K-quant base layers. Packs with MXFP4
  base layers keep full-layer lookahead. Extra copies can use the staging space during decode.
- Use `--expert-profile-save PATH` to learn a starting order across all expert layers, including each
  draft step. The engine loads an existing file at that path after checking its layout and router
  fingerprint. Keep a separate path per pack. Use `--expert-profile-save-every 0` to save only on exit.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer keeps one FP8 row of 528
  bytes and one indexer row of 132 bytes a position, about 5.3 KB a position in all. The MTP cache adds 1,156 bytes per position.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Images: `--vision dynamic` reads them on the main card, with temporary buffers sized for each picture.

## Flags

- `--max-context N`: default 32,768, up to 1,048,576.
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and the pack still includes its experts.
- `--kv fp8|int8`: the attention cache's rows (default fp8).
