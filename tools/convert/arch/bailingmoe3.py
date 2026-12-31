"""Moon-Beam / Bailing MoE V3 (GGUF architecture `bailingmoe3`).

The released checkpoint and its GGUF use the same layer contract as the reference
`BailingMoeV3ForCausalLM`: KDA layers have full f/g projections, MLA layers have
low-rank q/kv projections, head-wise output gating and a rotary part, and the
router selects groups before selecting experts.  They are not the `glm5-next`
contract: there are no hyper-connection or sparse-indexer tensors here.
"""
from __future__ import annotations

from . import Arch, gguf_stem, register

P = "bailingmoe3."

# The MIT license of the Moon-Beam repository.  Keep the full text in the pack:
# the model card declares `license: mit` but does not ship a separate LICENSE file.
MIT = """MIT License

Copyright (c) 2026 tablinum

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


class BailingMoe3(Arch):
    name = "bailingmoe3"
    # This architecture has no hyper-connection section and no embedded MTP
    # block in the main GGUF.  A separate draft GGUF is handled explicitly later.
    side_sections = False
    mmproj_only = False
    needs_hf_dir = True
    sampling_kv = {}

    def mtp_layers(self, kv):
        return []

    def expert_layers(self, kv, model):
        from model_sections import ConvertError
        first = int(kv[P + "leading_dense_block_count"])
        last = int(kv[P + "block_count"])
        expected = list(range(first, last))
        missing = [layer for layer in expected if f"blk.{layer}.ffn_gate_exps.weight" not in model.where]
        if missing:
            raise ConvertError(f"bailingmoe3 layers without routed experts: {missing}; expected every layer from {first} to {last - 1}")
        unexpected = [layer for layer in range(first) if f"blk.{layer}.ffn_gate_exps.weight" in model.where]
        if unexpected:
            raise ConvertError(f"dense leading bailingmoe3 layers unexpectedly have routed experts: {unexpected}")
        return expected

    def license(self, kv):
        lic = {"name": "MIT", "text": MIT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        stem = gguf_stem(first_gguf)
        return stem if stem.lower().startswith("moon-beam") else "Moon-Beam"

    def hf_meta(self, hf_dir):
        """Validate the public config for fields that the GGUF does not carry."""
        from model_sections import ConvertError
        import json
        path = hf_dir / "config.json"
        if not path.is_file():
            raise ConvertError(f"missing {path} (--hf-dir is the Moon-Beam checkpoint)")
        conf = json.loads(path.read_text(encoding="utf-8"))
        if conf.get("model_type") != "bailing_hybrid":
            raise ConvertError(f"{path} is model_type {conf.get('model_type')!r}, not bailing_hybrid")
        for key in ("no_kda_lora", "rope_interleave"):
            if not isinstance(conf.get(key), bool):
                raise ConvertError(f"{path}: {key} must be boolean")
        if conf.get("num_nextn_predict_layers") != 0:
            raise ConvertError(f"{path}: the main Moon-Beam checkpoint must have num_nextn_predict_layers=0")
        return {
            "license": {"name": "MIT", "text": MIT},
            "hf_config": conf,
            "geometry": {"no_kda_lora": conf["no_kda_lora"], "rope_interleave": conf["rope_interleave"]},
        }

    def check(self, kv, own):
        from model_sections import ConvertError
        import math

        def value(key, default=None):
            v = kv.get(P + key, default)
            if v is None:
                raise ConvertError(f"the GGUF lacks bailingmoe3.{key}")
            return v

        def integer(key, default=None):
            v = value(key, default)
            if isinstance(v, bool):
                raise ConvertError(f"bailingmoe3.{key} is not an integer: {v!r}")
            try:
                i = int(v)
            except (TypeError, ValueError, OverflowError):
                raise ConvertError(f"bailingmoe3.{key} is not an integer: {v!r}") from None
            if isinstance(v, float) and v != i:
                raise ConvertError(f"bailingmoe3.{key} is not an integer: {v!r}")
            return i

        def floating(key, default=None):
            v = value(key, default)
            if isinstance(v, bool):
                raise ConvertError(f"bailingmoe3.{key} is not a number: {v!r}")
            try:
                f = float(v)
            except (TypeError, ValueError, OverflowError):
                raise ConvertError(f"bailingmoe3.{key} is not a number: {v!r}") from None
            if not math.isfinite(f):
                raise ConvertError(f"bailingmoe3.{key} must be finite: {v!r}")
            return f

        n = integer("block_count")
        if n <= 0:
            raise ConvertError("bailingmoe3.block_count must be positive")
        if integer("nextn_predict_layers", 0):
            raise ConvertError("the main bailingmoe3 GGUF must not contain next-n blocks; use the separate MTP source")
        if kv.get("tokenizer.ggml.pre") != "bailingmoe2":
            raise ConvertError("bailingmoe3 requires the bailingmoe2 tokenizer pre-tokenizer; refusing a fallback pattern")
        if kv.get("tokenizer.ggml.normalizer.nfc") is not True:
            raise ConvertError("bailingmoe3 requires tokenizer.ggml.normalizer.nfc=true")
        if kv.get("tokenizer.ggml.clean_spaces") is not False:
            raise ConvertError("bailingmoe3 requires tokenizer.ggml.clean_spaces=false")
        kinds = kv.get(P + "attention.head_count_kv")
        if not isinstance(kinds, list) or len(kinds) != n:
            raise ConvertError(f"attention.head_count_kv lists {len(kinds) if kinds else 0} layers, the model has {n}")
        if any(int(x) not in (0, 1) for x in kinds):
            raise ConvertError("attention.head_count_kv holds a value other than 0 (KDA) or 1 (MLA)")

        integer_keys = (
            "context_length", "embedding_length", "vocab_size", "feed_forward_length",
            "attention.head_count", "attention.key_length", "attention.key_length_mla",
            "attention.value_length", "attention.value_length_mla", "attention.q_lora_rank",
            "attention.kv_lora_rank", "kda.head_dim", "ssm.conv_kernel", "expert_count",
            "expert_used_count", "expert_group_count", "expert_group_used_count",
            "expert_shared_count", "expert_feed_forward_length", "expert_shared_feed_forward_length",
            "expert_gating_func", "leading_dense_block_count", "rope.dimension_count",
        )
        for key in integer_keys:
            integer(key)
        for key in ("context_length", "embedding_length", "vocab_size", "feed_forward_length",
                    "attention.head_count", "attention.key_length", "attention.key_length_mla",
                    "attention.value_length", "attention.value_length_mla", "attention.q_lora_rank",
                    "attention.kv_lora_rank", "kda.head_dim", "ssm.conv_kernel", "expert_count",
                    "expert_used_count", "expert_group_count", "expert_group_used_count",
                    "expert_feed_forward_length", "expert_shared_feed_forward_length"):
            if integer(key) <= 0:
                raise ConvertError(f"bailingmoe3.{key} must be positive")
        if floating("attention.layer_norm_rms_epsilon") <= 0:
            raise ConvertError("bailingmoe3.attention.layer_norm_rms_epsilon must be positive")
        floating("kda.gate_lower_bound")
        if kv.get(P + "kda.safe_gate") is not True:
            raise ConvertError("bailingmoe3.kda.safe_gate must be true for this model contract")
        if kv.get(P + "expert_weights_norm") is not True:
            raise ConvertError("bailingmoe3.expert_weights_norm must be true")
        if integer("expert_gating_func") != 2:
            raise ConvertError("bailingmoe3.expert_gating_func must be 2 (sigmoid)")
        if floating("expert_weights_scale") <= 0:
            raise ConvertError("bailingmoe3.expert_weights_scale must be positive")
        if floating("rope.freq_base") <= 0:
            raise ConvertError("bailingmoe3.rope.freq_base must be positive")

        dense = integer("leading_dense_block_count")
        if not 0 <= dense < n:
            raise ConvertError(f"leading_dense_block_count is {dense} of {n} layers")
        experts = integer("expert_count")
        used = integer("expert_used_count")
        groups = integer("expert_group_count")
        group_used = integer("expert_group_used_count")
        if used > experts or group_used > groups or experts % groups:
            raise ConvertError("the expert/group counts are inconsistent")
        if used > group_used * (experts // groups):
            raise ConvertError("expert_used_count exceeds the experts available in the selected groups")
        if integer("expert_shared_count") < 0:
            raise ConvertError("expert_shared_count cannot be negative")

        rope = integer("rope.dimension_count")
        kv_lora = integer("attention.kv_lora_rank")
        qk_mla = integer("attention.key_length_mla")
        if not 0 < rope < qk_mla:
            raise ConvertError("rope.dimension_count must be positive and smaller than the MLA head width")
        if integer("attention.key_length") != kv_lora + rope:
            raise ConvertError("attention.key_length must be kv_lora_rank + rope.dimension_count")
        if integer("attention.value_length") != integer("attention.value_length_mla"):
            raise ConvertError("attention.value_length and attention.value_length_mla disagree")

    def check_tensors(self, tensors, kv=None):
        """Check the tensor names and GGUF-order shapes the runtime will read.

        Expert tensors are checked by `model_sections.Experts`; this hook sees
        the remaining tensors.  A missing or differently shaped attention or
        router tensor is refused instead of being converted as another
        architecture's placeholder.
        """
        from model_sections import ConvertError

        if kv is None:
            return
        names = set(tensors)

        def shape(name, want):
            t = tensors.get(name)
            if t is None:
                raise ConvertError(f"the GGUF has no {name}")
            got = tuple(int(d) for d in t.shape)
            if got != tuple(want):
                raise ConvertError(f"{name} has shape {got}, expected {tuple(want)}")
            return t

        e = int(kv[P + "embedding_length"])
        vocab = int(kv[P + "vocab_size"])
        heads = int(kv[P + "attention.head_count"])
        n = int(kv[P + "block_count"])
        kinds = [int(x) for x in kv[P + "attention.head_count_kv"]]
        dense = int(kv[P + "leading_dense_block_count"])
        kda_dim = int(kv[P + "kda.head_dim"])
        conv = int(kv[P + "ssm.conv_kernel"])
        d_kda = heads * kda_dim
        q_lora = int(kv[P + "attention.q_lora_rank"])
        kv_lora = int(kv[P + "attention.kv_lora_rank"])
        rope = int(kv[P + "rope.dimension_count"])
        qk_mla = int(kv[P + "attention.key_length_mla"])
        qk_nope = qk_mla - rope
        v_dim = int(kv[P + "attention.value_length_mla"])
        experts = int(kv[P + "expert_count"])
        shared = int(kv[P + "expert_shared_count"])
        shared_ff = int(kv[P + "expert_shared_feed_forward_length"]) * shared
        dense_ff = int(kv[P + "feed_forward_length"])

        shape("token_embd.weight", (e, vocab))
        shape("output.weight", (e, vocab))
        shape("output_norm.weight", (e,))

        for layer, kind in enumerate(kinds):
            b = f"blk.{layer}."
            shape(b + "attn_norm.weight", (e,))
            shape(b + "ffn_norm.weight", (e,))
            if kind == 0:
                d = d_kda
                shape(b + "attn_output.weight", (d, e))
                for part in ("q", "k", "v"):
                    shape(b + f"attn_{part}.weight", (e, d))
                    shape(b + f"ssm_conv1d_{part}.weight", (conv, 1, d))
                shape(b + "ssm_beta.weight", (e, heads))
                shape(b + "ssm_dt.bias", (d,))
                shape(b + "ssm_norm.weight", (kda_dim,))
                a = tensors.get(b + "ssm_a")
                if a is None or tuple(int(x) for x in a.shape) not in ((1, heads), (heads,)):
                    raise ConvertError(f"{b}ssm_a has an unexpected shape; expected [{heads}] or [1, {heads}]")
                # no_kda_lora stores one full projection as ssm_f_a/g_a.  The
                # low-rank form is accepted only when both halves are present.
                for prefix in ("f", "g"):
                    a = tensors.get(b + f"ssm_{prefix}_a.weight")
                    bhalf = tensors.get(b + f"ssm_{prefix}_b.weight")
                    if a is None:
                        raise ConvertError(f"the GGUF has no {b}ssm_{prefix}_a.weight")
                    ashape = tuple(int(x) for x in a.shape)
                    bshape = tuple(int(x) for x in bhalf.shape) if bhalf is not None else None
                    if ashape == (e, d) and bshape is None:
                        continue
                    if ashape == (e, kda_dim) and bshape == (kda_dim, d):
                        continue
                    raise ConvertError(f"{b}ssm_{prefix}_a/b have shapes {ashape} and {bshape}; expected a full "
                                       f"[{e}, {d}] projection or low-rank [{e}, {kda_dim}] + [{kda_dim}, {d}]")
            else:
                d = heads * v_dim
                shape(b + "attn_output.weight", (d, e))
                shape(b + "attn_q_a.weight", (e, q_lora))
                shape(b + "attn_q_a_norm.weight", (q_lora,))
                shape(b + "attn_q_b.weight", (q_lora, heads * qk_mla))
                shape(b + "attn_kv_a_mqa.weight", (e, kv_lora + rope))
                shape(b + "attn_kv_a_norm.weight", (kv_lora,))
                shape(b + "attn_k_b.weight", (qk_nope, kv_lora, heads))
                shape(b + "attn_v_b.weight", (kv_lora, v_dim, heads))
                shape(b + "attn_gate.weight", (e, heads))
                if any(name.startswith(b + "indexer.") for name in names):
                    raise ConvertError(f"layer {layer} has indexer tensors; bailingmoe3 uses full MLA attention")

            if layer < dense:
                shape(b + "ffn_gate.weight", (e, dense_ff))
                shape(b + "ffn_up.weight", (e, dense_ff))
                shape(b + "ffn_down.weight", (dense_ff, e))
            else:
                shape(b + "ffn_gate_inp.weight", (e, experts))
                shape(b + "exp_probs_b.bias", (experts,))
                if shared:
                    shape(b + "ffn_gate_shexp.weight", (e, shared_ff))
                    shape(b + "ffn_up_shexp.weight", (e, shared_ff))
                    shape(b + "ffn_down_shexp.weight", (shared_ff, e))
            if any(name.startswith(b + "hc_") for name in names):
                raise ConvertError(f"layer {layer} has hyper-connection tensors; bailingmoe3 has no hyper-connections")

    def meta_extra(self, kv, tensors, own):
        return {
            "arch": self.name,
            "geometry": {k[len(P):]: v for k, v in kv.items() if k.startswith(P)},
        }


register(BailingMoe3(), "bailingmoe3")
