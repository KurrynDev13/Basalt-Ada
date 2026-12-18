"""NemoChonk GGUF conventions and mixed gateless expert layout."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import mistral5_gguf as G
import checkpoint_mistral5 as M
from gguf_reader import GGML_TYPES, TensorInfo


class MistralGGUFTest(unittest.TestCase):
    def test_gdp_updates(self):
        for width in (1, 64, 128):
            x = np.arange(24 * 3 * width * 4).reshape(24, 3, width, 4)
            src = x.transpose(1, 0, 2, 3).reshape(-1, 4)
            np.testing.assert_array_equal(G.head_major(src, 24, 3), x.reshape(-1, 4))

    def test_folded_streams(self):
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        x = np.array([-3., 1., 0.])
        for role, factor in (("read", 1), ("write", 2)):
            np.testing.assert_allclose(G.residual_logits(factor * sigmoid(x), role, 0.1), x, atol=1e-6)
        retain = np.diag(1 - 0.1 * sigmoid(-x)).astype(np.float16)
        y = G.residual_logits(retain.astype(np.float32), "retain", 0.1)
        np.testing.assert_allclose(1 - 0.1 * sigmoid(-y), retain.diagonal(), atol=1e-6)
        retain[1, 2] = 1
        with self.assertRaises(M.S.ConvertError):
            G.residual_logits(retain, "retain", 0.1)

    def test_native_layout(self):
        pairs = [(17, 21), (17, 17), (19, 16), (16, 16), (17, 22), (10, 11), (11, 12), (12, 14), (39, 39)]
        g = SimpleNamespace(latent=256, ff_exp=256, n_expert=2, moe=list(range(0, 2 * len(pairs), 2)), mtp=None)
        src = G.Source.__new__(G.Source)
        src.block, src.tensors = [i for i in range(len(pairs)) for _ in range(2)], {}
        expected = bytearray()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows"
            with p.open("wb") as f:
                for i, (up, down) in enumerate(pairs):
                    matrices = []
                    for role, fmt in (("up", up), ("down", down)):
                        name = f"blk.{i}.ffn_{role}_exps.weight"
                        t = TensorInfo(name, [256, 256, 2, 1], fmt, GGML_TYPES[fmt], f.tell())
                        src.tensors[name] = (str(p), t.offset, t)
                        rows = [bytes([i * 4 + len(matrices) * 2 + e]) * (t.expected_bytes() // 2) for e in range(2)]
                        f.write(b"".join(rows))
                        matrices.append(rows)
                    for pair in zip(*matrices):
                        expected.extend(b"".join(pair))
            plan = G.Experts(None, g, src)
            self.assertEqual(b"".join(M._job(j) for j in plan.jobs()), expected)
            self.assertEqual(plan.total, len(expected))
            self.assertIn(b"0 17 21 0 47104", plan.layout_text())
            self.assertIn(b"1 17 17 94208 37888", plan.layout_text())
            with self.assertRaises(M.S.ConvertError):
                src.need("blk.0.ffn_up_exps.weight", [2, 256, 512])

    def test_unsupported_expert(self):
        g = SimpleNamespace(latent=256, ff_exp=256, n_expert=2, moe=[0], mtp=None)
        src = G.Source.__new__(G.Source)
        name = "blk.0.ffn_up_exps.weight"
        src.block, src.tensors = [0], {name: ("", 0, TensorInfo(name, [256, 256, 2], 0, "F32", 0))}
        with self.assertRaisesRegex(M.S.ConvertError, "unsupported expert type F32"):
            G.Experts(None, g, src)
