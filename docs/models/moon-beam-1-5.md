# Moon-Beam 1.5 8B A1B

The experimental `bailingmoe3` adapter serves the text-only Q4_K_M checkpoint on one Ada GPU.
It keeps all 128 experts of each of the 23 routed layers on the GPU. Each token selects eight experts per routed layer.
The other feed-forward layer is dense. The decoder interleaves 18 gated delta layers with six latent attention layers.

## Pack

Use the [main Q4_K_M GGUF](https://huggingface.co/tablinum/Moon-Beam-1.5-8B-A1B-GGUF/blob/main/Moon-Beam-1.5-8B-A1B-Q4_K_M.gguf)
and matching [configuration and tokenizer](https://huggingface.co/tablinum/Moon-Beam-1.5-8B-A1B).
The separate MTP draft head is unsupported. Run from the source tree with the project's Python
dependencies installed. If you already have the files, skip the two Hugging Face CLI commands.

```console
hf download tablinum/Moon-Beam-1.5-8B-A1B-GGUF Moon-Beam-1.5-8B-A1B-Q4_K_M.gguf --local-dir .
hf download tablinum/Moon-Beam-1.5-8B-A1B config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja --local-dir moon-beam-bf16
python tools/convert/convert.py --gguf Moon-Beam-1.5-8B-A1B-Q4_K_M.gguf --hf-dir moon-beam-bf16 --no-vision --out Moon-Beam-1.5-8B-A1B-Q4_K_M.basalt
python tools/convert/convert.py --gguf Moon-Beam-1.5-8B-A1B-Q4_K_M.gguf --hf-dir moon-beam-bf16 --no-vision --verify Moon-Beam-1.5-8B-A1B-Q4_K_M.basalt
```

## Build and run

Follow [the build instructions](../building.md) with `-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=bailingmoe3`.
Build the `basalt` target. Keep the converted pack on fast local storage for shorter startup times. With `bin` on the path, inspect memory before starting the local API.

```console
basalt --model Moon-Beam-1.5-8B-A1B-Q4_K_M.basalt --max-context 8192 --gpu-plan
basalt serve Moon-Beam-1.5-8B-A1B-Q4_K_M.basalt --host 127.0.0.1 --port 18775 --alias moon-beam-1.5 --max-context 8192
```

The server renders the pack's own Jinja template. For direct answers, set `chat_template_kwargs.enable_thinking` to
`false` in a chat request. The model uses `<|role_end|>` and `<|endoftext|>` to end generation.

## Memory and limits

The recurrent state uses FP32. Each of the six attention layers stores a single 576-element FP16 key per token, for
6,912 bytes per token in total. The dry run counts model buffers and reserved workspace. Keep additional room for the
driver and other applications. The architecture allows up to 131,072 tokens. Long contexts depend on available memory
and have not been validated to this limit.

This path runs one sequence. Prefill processes up to 768 tokens per chunk using batched quantized projections
and grouped experts. Chunks shorter than eight tokens use the single-token path. CUDA graphs replay decode at
capacities of 512, 2,560 and 8,192 tokens, capped by the configured context. Positions at or above 8,192 use
the uncaptured path. The local performance tests used an 8,192-token context.

A new sequence resets the convolution window and delta state. Inputs must be contiguous within a sequence.
MTP, CPU expert offload, adapters, vision, speculative decoding, prompt snapshots and concurrent slots are
unsupported. Use the main model alone.

## Validation

Build the `bailingmoe3_parity`, `kda_parity`, `kda_front_parity`, `kda_norm_parity`, `model_registry_test` and
`tokenizer_test` targets with testing enabled. Run them through CTest. The projection tests decode random Q4_K,
Q5_0 and Q6_K blocks on the CPU and accumulate reference dot products in double precision. Group selection, weights,
RoPE, latent attention, normalization, gates and state updates have independent numerical checks.
The tokenizer tests use the converted vocabulary. Text can diverge from other GGUF implementations when token scores
are close. Several decode projections share Q8_1 activations. The batched attention and CUDA graph paths use
FP16 matrix inputs with FP32 accumulation. The kernel checks above cover individual operations. Recheck full
model quality and speed separately when changing quantization, prompt batching or graph capture.
