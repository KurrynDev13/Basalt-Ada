"""Synthetic validation for the Moon-Beam / Bailing MoE V3 converter contract."""
import copy
import json
import pathlib
import sys
import tempfile
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from arch import for_architecture  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from model_sections import ConvertError  # noqa: E402

P = "bailingmoe3."
ARCH = for_architecture("bailingmoe3")


def metadata():
    return {
        "tokenizer.ggml.pre": "bailingmoe2",
        "tokenizer.ggml.normalizer.nfc": True,
        "tokenizer.ggml.clean_spaces": False,
        P + "block_count": 4,
        P + "attention.head_count_kv": [0, 1, 0, 1],
        P + "context_length": 32,
        P + "embedding_length": 8,
        P + "vocab_size": 16,
        P + "feed_forward_length": 5,
        P + "attention.head_count": 2,
        P + "attention.key_length": 6,
        P + "attention.key_length_mla": 6,
        P + "attention.value_length": 2,
        P + "attention.value_length_mla": 2,
        P + "attention.q_lora_rank": 3,
        P + "attention.kv_lora_rank": 4,
        P + "attention.layer_norm_rms_epsilon": 1e-6,
        P + "kda.head_dim": 2,
        P + "kda.gate_lower_bound": -5.0,
        P + "kda.safe_gate": True,
        P + "ssm.conv_kernel": 3,
        P + "expert_count": 4,
        P + "expert_used_count": 2,
        P + "expert_group_count": 2,
        P + "expert_group_used_count": 1,
        P + "expert_shared_count": 1,
        P + "expert_feed_forward_length": 3,
        P + "expert_shared_feed_forward_length": 3,
        P + "expert_gating_func": 2,
        P + "expert_weights_norm": True,
        P + "expert_weights_scale": 2.5,
        P + "leading_dense_block_count": 1,
        P + "rope.dimension_count": 2,
        P + "rope.freq_base": 10000.0,
    }


def tensor(name, shape):
    return TensorInfo(name, list(shape), 4, "BF16", 0)


def tensors(kv):
    e = kv[P + "embedding_length"]
    vocab = kv[P + "vocab_size"]
    heads = kv[P + "attention.head_count"]
    n = kv[P + "block_count"]
    dense = kv[P + "leading_dense_block_count"]
    kda_dim = heads * kv[P + "kda.head_dim"]
    head_dim = kv[P + "kda.head_dim"]
    conv = kv[P + "ssm.conv_kernel"]
    q_lora = kv[P + "attention.q_lora_rank"]
    kv_lora = kv[P + "attention.kv_lora_rank"]
    rope = kv[P + "rope.dimension_count"]
    qk_mla = kv[P + "attention.key_length_mla"]
    qk_nope = qk_mla - rope
    v_dim = kv[P + "attention.value_length_mla"]
    experts = kv[P + "expert_count"]
    shared = kv[P + "expert_shared_count"]
    shared_ff = kv[P + "expert_shared_feed_forward_length"] * shared
    dense_ff = kv[P + "feed_forward_length"]
    out = {
        "token_embd.weight": tensor("token_embd.weight", (e, vocab)),
        "output.weight": tensor("output.weight", (e, vocab)),
        "output_norm.weight": tensor("output_norm.weight", (e,)),
    }

    def add(name, shape):
        out[name] = tensor(name, shape)

    for layer, kind in enumerate(kv[P + "attention.head_count_kv"]):
        b = f"blk.{layer}."
        add(b + "attn_norm.weight", (e,))
        add(b + "ffn_norm.weight", (e,))
        if kind == 0:
            add(b + "attn_output.weight", (kda_dim, e))
            for part in ("q", "k", "v"):
                add(b + f"attn_{part}.weight", (e, kda_dim))
                add(b + f"ssm_conv1d_{part}.weight", (conv, 1, kda_dim))
            add(b + "ssm_beta.weight", (e, heads))
            add(b + "ssm_dt.bias", (kda_dim,))
            add(b + "ssm_norm.weight", (head_dim,))
            add(b + "ssm_a", (heads,))
            for prefix in ("f", "g"):
                add(b + f"ssm_{prefix}_a.weight", (e, kda_dim))
        else:
            add(b + "attn_output.weight", (heads * v_dim, e))
            add(b + "attn_q_a.weight", (e, q_lora))
            add(b + "attn_q_a_norm.weight", (q_lora,))
            add(b + "attn_q_b.weight", (q_lora, heads * qk_mla))
            add(b + "attn_kv_a_mqa.weight", (e, kv_lora + rope))
            add(b + "attn_kv_a_norm.weight", (kv_lora,))
            add(b + "attn_k_b.weight", (qk_nope, kv_lora, heads))
            add(b + "attn_v_b.weight", (kv_lora, v_dim, heads))
            add(b + "attn_gate.weight", (e, heads))
        if layer < dense:
            add(b + "ffn_gate.weight", (e, dense_ff))
            add(b + "ffn_up.weight", (e, dense_ff))
            add(b + "ffn_down.weight", (dense_ff, e))
        else:
            add(b + "ffn_gate_inp.weight", (e, experts))
            add(b + "exp_probs_b.bias", (experts,))
            if shared:
                add(b + "ffn_gate_shexp.weight", (e, shared_ff))
                add(b + "ffn_up_shexp.weight", (e, shared_ff))
                add(b + "ffn_down_shexp.weight", (shared_ff, e))
    return out


class BailingMoe3Contract(unittest.TestCase):
    def setUp(self):
        self.kv = metadata()
        self.tensors = tensors(self.kv)

    def test_valid_kda_mla_and_float_metadata(self):
        ARCH.check(self.kv, {})
        ARCH.check_tensors(self.tensors, self.kv)
        self.assertEqual(self.kv[P + "expert_weights_scale"], 2.5)
        self.assertEqual(ARCH.meta_extra(self.kv, self.tensors, {})["arch"], "bailingmoe3")

    def test_dense_leading_layer_expert_layout_is_exact(self):
        where = {name: None for name in self.tensors}
        where.update({f"blk.{layer}.ffn_gate_exps.weight": None for layer in range(1, 4)})
        model = types.SimpleNamespace(where=where)
        self.assertEqual(ARCH.expert_layers(self.kv, model), [1, 2, 3])
        del where["blk.2.ffn_gate_exps.weight"]
        with self.assertRaisesRegex(ConvertError, "layers without routed experts"):
            ARCH.expert_layers(self.kv, model)
        where["blk.2.ffn_gate_exps.weight"] = None
        where["blk.0.ffn_gate_exps.weight"] = None
        with self.assertRaisesRegex(ConvertError, "dense leading"):
            ARCH.expert_layers(self.kv, model)

    def test_bad_kda_and_mla_shapes_are_refused(self):
        bad = dict(self.tensors)
        bad["blk.0.ssm_f_a.weight"] = tensor("blk.0.ssm_f_a.weight", (8, 2))
        with self.assertRaisesRegex(ConvertError, "ssm_f_a"):
            ARCH.check_tensors(bad, self.kv)
        bad = dict(self.tensors)
        bad["blk.1.attn_k_b.weight"] = tensor("blk.1.attn_k_b.weight", (4, 4, 1))
        with self.assertRaisesRegex(ConvertError, "attn_k_b"):
            ARCH.check_tensors(bad, self.kv)

    def test_grouped_router_metadata_is_checked(self):
        for key, value in (("expert_group_count", 3), ("expert_used_count", 5)):
            kv = copy.deepcopy(self.kv)
            kv[P + key] = value
            with self.subTest(key=key), self.assertRaises(ConvertError):
                ARCH.check(kv, {})

    def test_nonfinite_and_nonpositive_float_metadata_is_refused(self):
        for key, value in (("rope.freq_base", float("nan")), ("expert_weights_scale", 0.0)):
            kv = copy.deepcopy(self.kv)
            kv[P + key] = value
            with self.subTest(key=key), self.assertRaises(ConvertError):
                ARCH.check(kv, {})

    def test_tokenizer_contract_is_not_fallback(self):
        for key, value in (("tokenizer.ggml.pre", "qwen35"),
                           ("tokenizer.ggml.normalizer.nfc", False),
                           ("tokenizer.ggml.clean_spaces", True)):
            kv = copy.deepcopy(self.kv)
            kv[key] = value
            with self.subTest(key=key), self.assertRaises(ConvertError):
                ARCH.check(kv, {})

    def test_hf_config_supplies_missing_geometry(self):
        conf = {"model_type": "bailing_hybrid", "no_kda_lora": True,
                "rope_interleave": True, "num_nextn_predict_layers": 0}
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "config.json"
            path.write_text(json.dumps(conf), encoding="utf-8")
            extra = ARCH.hf_meta(pathlib.Path(d))
        self.assertEqual(extra["geometry"], {"no_kda_lora": True, "rope_interleave": True})
        self.assertEqual(extra["hf_config"], conf)


if __name__ == "__main__":
    unittest.main()
