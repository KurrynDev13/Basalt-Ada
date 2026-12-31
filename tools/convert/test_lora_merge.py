"""Unit checks for converter-time PEFT LoRA merging into Qwen4 Q8_0 projections."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_sections as S
from lora_merge import LoraAdapter


def write_safetensors(path, tensors):
    header = {}
    data = bytearray()
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        start = len(data)
        data += a.astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [start, len(data)]}
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(data))


class LoraMergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_peft_names_map_to_gguf_and_merge_uses_alpha_over_rank(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((4, 32), dtype=np.float32)
        b = rng.standard_normal((64, 4), dtype=np.float32)
        base = rng.standard_normal((64, 32), dtype=np.float32)
        raw = S.q8_0(base.reshape(-1))
        alpha, r = 8.0, 4
        write_safetensors(self.dir / "adapter_model.safetensors", {
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": b,
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight": rng.standard_normal((4, 64), dtype=np.float32),
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight": rng.standard_normal((32, 4), dtype=np.float32),
        })
        (self.dir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}), encoding="utf-8")
        lora = LoraAdapter(self.dir, {"blk.3.attn_q.weight", "blk.0.ssm_out.weight"})
        self.assertEqual(set(lora.targets), {"blk.3.attn_q.weight", "blk.0.ssm_out.weight"})
        got = lora.apply("blk.3.attn_q.weight", np.frombuffer(raw, dtype=np.uint8), "Q8_0", [32, 64])
        vals = S._dequantize(np.frombuffer(raw, dtype=np.uint8), "Q8_0").reshape(64, 32)
        want = S.q8_0((vals + (b @ a) * (alpha / r)).reshape(-1))
        self.assertEqual(got, want)
        got_bf16 = lora.apply("blk.3.attn_q.weight", np.frombuffer(raw, dtype=np.uint8), "Q8_0",
                              [32, 64], store="BF16")
        self.assertEqual(len(got_bf16), 64 * 32 * 2)
        self.assertIsNone(lora.apply("blk.4.attn_q.weight", np.frombuffer(raw, dtype=np.uint8), "Q8_0", [32, 64]))

    def test_unknown_target_is_refused(self):
        write_safetensors(self.dir / "adapter_model.safetensors", {
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": np.zeros((4, 32), dtype=np.float32),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": np.zeros((64, 4), dtype=np.float32),
            "model.layers.3.mlp.down_proj.lora_A.weight": np.zeros((4, 32), dtype=np.float32),
        })
        (self.dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}), encoding="utf-8")
        with self.assertRaises(S.ConvertError):
            LoraAdapter(self.dir, {"blk.3.attn_q.weight"})

    def test_missing_model_tensor_is_refused(self):
        write_safetensors(self.dir / "adapter_model.safetensors", {
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": np.zeros((4, 32), dtype=np.float32),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": np.zeros((64, 4), dtype=np.float32),
        })
        (self.dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}), encoding="utf-8")
        with self.assertRaises(S.ConvertError):
            LoraAdapter(self.dir, set())


if __name__ == "__main__":
    unittest.main()
