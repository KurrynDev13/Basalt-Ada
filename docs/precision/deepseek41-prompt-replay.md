# DeepSeek-V4.1-Flash prompt replay

Part of [DeepSeek's precision page](deepseek41.md), which describes the [prompt skip](deepseek41.md#prompt-skip) this shortens.

`--prompt-replay` (off by default, **changes output**) shortens the prompt skip: layers 20 to 39 run only a read's last 128
positions (their window), and 8 more that the window rings can step back, with their windows clipped there. Every earlier row
stops at layer 20's compressor. DeepSeek's technical report replays 128 positions in its own prefill and simulates that in
post-training.

- State is saved only from one position before a replayed read's end on, so that a restored state's window rings can still
  step back. Within a session, a rewind in place goes back at most 8 positions from the furthest one written,
  and not past the replay's start; anything further restores a saved state.
- A slot can copy another slot's checkpoint directly only where that slot could save one, so after a replayed read an earlier
  checkpoint comes from the conversation cache in RAM (`--conversation-cache-mib`), or the prefix is read again.
- Conversations saved on disk with the flag are not resumed by a server without it, nor the other way round.
- The drafter's features of a replayed read come from the same rows at every layer it taps; its window holds only replayed rows.

## Cost

- Measured on v0.11.0, one card at 450 W, engine defaults, against the same build without the flag. The tokens
  generated after a read, 24 prompts of 1K to 6K tokens (3,798 rows): KL 0.0045 ± 0.0003 and the same top-1 on 97.7 to 97.8% of rows, where two runs without the
  flag give 0.0037 ± 0.0002 and 98.3%. 30 of 30 planted facts recalled. At 12K, 24K and 48K tokens (24
  prompts, 3,739 rows, a fixed answer scored): KL 0.0044 ± 0.0002 and 97.4%; two runs without the flag, 0.0040 ± 0.0002 and
  97.2%.
- Against BF16, the quality gate on 1214 UD-IQ1_M: 100 chunks, one card, placement fixed (`--diag-tier-frozen --diag-tier-ram
  304`). It reads each chunk's first 256 tokens as a prompt, of which layers 20 to 39 then run the last 136, and scores the
  rest through decode. KL 0.3545 without the flag and 0.3568 with it (paired difference +0.0023 ± 0.0007), top-1 81.25% and
  81.19% (-0.07 ± 0.06 points), PPL 3.1808 and 3.1977 (ratio up 0.0062 ± 0.0013). The base is the 1017 BF16 one, so only
  the differences measure the flag.
- On v0.12.0 with 1214 STQ 1.75 bpw, scored against the exact read: 1,524 rows in prompts of 8,000 tokens and more, KL 0.0050 (0.0029 to
  0.0073), PPL ratio 1.014 (1.003 to 1.026), the same top-1 on 97.2% of rows. In recorded agent sessions, 12,508 reply tokens:
  KL 0.0081 ± 0.0008 and 97.5%, where the exact read scored twice gives 0.0055 ± 0.0004 and 97.6%.
- The chat-conversation [quality suite](quality-suite.md) against BF16 has not been run with the flag.

## Speed

RTX 4090, 1214 STQ 1.75 bpw, `basalt-bench`, one build (ee9142ccf) without and with the flag in the order off, on, on, off.
The second and third read of each run, t/s:

| prompt | off, runs 1 and 4 | on, runs 2 and 3 | |
|---:|---:|---:|---:|
| 1,024 | 558, 562 | 709, 710 | +27% |
| 2,048 | 846, 848 | 1,092, 1,090 | +29% |
| 4,096 | 1,543, 1,538 | 1,974, 1,980 | +28% |
| 8,192 | 2,424, 2,426 | 2,913, 2,912 | +20% |
| 16,384 | 3,168, 3,164 | 3,560, 3,560 | +12% |

Decode in the same runs, conversation: 74.9 and 75.0 t/s off, 75.3 and 73.7 on.
