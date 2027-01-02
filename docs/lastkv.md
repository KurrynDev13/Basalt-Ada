# LastKV retrofit packs

A Qwen4-35B-A3B pack can carry an optional `lastkv` section holding a [LastKV](https://github.com/Zefan-Cai/LastKV)
retrofit adapter (`sliding_1c` mode). The nine consumer full-attention layers (3, 7, 11, 15, 19, 23, 31, 35, 39) no
longer keep their own full-context K/V: each attends to its own recent window plus `sink_tokens` (1024) early tokens and
to donor layer 27's full K/V through small per-layer F32 adapters, under one joint softmax. Layer 27 keeps plain full
attention; the adapters are ignored in every other mode.

The adapters are a partial-RoPE/NoPE query projection (`mk_nope_hi`, `mk_rope_a/b_hi`, optional `dynq`) and an output
combine (`mv_hi` with a bounded SwiGLU residual `dyno`), chunk size 2048. The released weights are
[`LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview); they were fitted on the base
Qwen4-35B-A3B weights.

## Attach

```sh
python tools/convert/lastkv_prep.py --alphas lastkv_alphas.safetensors --config config.json --out DIR
python tools/convert/lastkv_attach.py --into PACK.basalt --lastkv DIR
```

`lastkv_prep.py` splits the released adapter file into `DIR` (`meta.json` plus `layer_<il>.safetensors`, F32 tensors per
consumer layer); `lastkv_attach.py` appends the `lastkv` section to a BF16 qwen4exp pack (base or LoRA-merged). The
section stores each tensor raw F32 at 256-byte boundaries and records `meta.lastkv` (donor, consumers, chunk_size,
sink_tokens, prev_chunk_mode, dimensions, tensor offsets). Only packs whose full-attention layers equal the consumer
layers plus the donor layer are accepted; `--undo-dir` rolls back. No other section moves. A pack without the section,
or an engine from before it, runs plain full attention.

## Requirements and behaviour

`--kv fp16` resident pools on one GPU. The pack's own store for a consumer layer becomes a ring of sink pages plus
window pages (`LastKV ring: QSA layer N own-KV pages X -> Y (sink A + ring B)`), used when the kept pages are fewer than
the logical pages; short contexts keep full pools. The donor layer keeps the whole context. Ring sessions disable
prompt checkpoints, cell copy / prefix sharing / conversation snapshot and slot preemption (those fall back to reading
the prompt again or keeping the slot); conversation cache, `--kv-resident`, `--kv-disk`, non-fp16 K/V, multi-GPU/TP/peer
prompt split and debug dump options keep the plain QSA path. Log lines:
`LastKV: 9 consumer layers, donor layer 27, chunk 2048, sink 1024` and
`LastKV ring: consumer pools keep sink 1024 + chunk 2048 (bound N cells), donor layer 27 keeps the full context`.

## Measured cost and quality

On a 12 GiB Ada card at `--kv fp16`: at 32K context each consumer layer keeps 2817 pages instead of 8192 (sink 256 +
ring 2561); with two slots the KV and state cost 0.06 GiB per slot against about 0.63 GiB plain. At 229,376 context the
cost is about 0.85 GiB per slot against 4.7 GiB plain, so two slots fit (1.7 GiB together against 9.4 GiB). Decode
throughput was at parity with plain QSA (single-slot and two-slot), and the nine layers add 1.85 ms to a 6-9 row
verify window at 2048 selected ids. Adapter weights add about 166 MB to the pack.

The released Preview adapters are fitted to the base weights, so on a LoRA-merged pack they are a small non-identity:
teacher-forced A/B measured a mean NLL penalty of +0.001 to +0.002 nats/token, perplexity ratio 1.001-1.003 and top-1
token agreement 94-97%. A Deep-Chunk-KL retrofit on the pack's own weights removes that drift. Keep the plain pack as
the reference when exact-match quality matters.
