# DeepSeek-V4.1-Flash short text guard

`--short-text-guard` (off by default, **changes output**; DeepSeek-V4.1-Flash-1214 only). The checkpoint routes a text's first
token through experts of its own; when another token of a short text takes them, the reply can break off or repeat itself
([cause](https://github.com/sgl-project/sglang/pull/58929)). With the flag, while prompt and reply together are at most 128
tokens, every text token but the first keeps off those 22 experts. Cached rows stay as they were computed.

Measured on v0.11.0-ada.4 (STQ 1.75 bpw, RTX 4090, `--spec 0`, frozen expert placement), mean ± one standard error; NLL
change per token and KLD are against the same build without the flag:

| | without | with |
|---|---:|---:|
| Damaged replies to 240 greetings (40, behind 0 to 96 words of system text) | 70 | 0 |
| 48 chat-form texts of 121 tokens, the reply's 60 rows: NLL change | | −0.009 ± 0.003 |
| the same: KLD / same first choice | | 0.0085 ± 0.0005 / 95.8% |
| 72 pieces of code, documentation and logs without chat form, 119 rows: NLL change | | +0.039 ± 0.006 |
| the same: KLD / same first choice | | 0.055 ± 0.002 / 89.6% |
