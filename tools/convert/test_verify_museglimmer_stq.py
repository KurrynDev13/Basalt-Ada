"""Tests for tools/convert/verify_museglimmer_stq.py: a synthetic dense-STQ Muse Glimmer pack is built
directly with ModelWriter, verified in stage 1 (structure/SHA), stage 2 (dequant against a synthetic
BF16 master) and checked for refusals (byte flip, bad attn_qgkv invariant, experts.layout present).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import stq  # noqa: E402
import verify_museglimmer_stq as V  # noqa: E402
from model_file import ModelWriter  # noqa: E402

ROWS, K, N = 6656, 4096, 24
LAYER = 0


def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header, body = {}, bytearray()
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def make_pack(path: pathlib.Path, *, specs: list[tuple[str, int, int, int]] | None = None,
              extra_section: str | None = None, dequant_sha: str | None = None) -> dict:
    """A minimal dense-STQ pack carrying one STQ tensor per `specs` (name, rows, K, rate_n) entry;
    by default the single reduced attn_output. `dequant_sha`, when given, is recorded as every
    tensor's meta.stq.tensors[name].dequant_sha256."""
    if specs is None:
        specs = [(f"blk.{LAYER}.attn_output.weight", ROWS, K, N)]
    rng = np.random.default_rng(11)
    blobs: list[bytes] = []
    infos: dict[str, dict] = {}
    for name, rows, kk, n in specs:
        trellis = rng.integers(0, 65536, size=(rows // 32, kk // 16, 2, n), dtype=np.uint16)
        suh = rng.uniform(0.1, 1.0, size=(kk,)).astype(np.float16)
        svh = rng.uniform(0.1, 1.0, size=(rows,)).astype(np.float16)
        trellis_raw = np.ascontiguousarray(trellis, dtype="<u2").tobytes()
        suh_raw = np.ascontiguousarray(suh, dtype="<f2").tobytes()
        svh_raw = np.ascontiguousarray(svh, dtype="<f2").tobytes()
        blob = trellis_raw + suh_raw + svh_raw
        blobs.append(blob)
        infos[name] = {"blob": blob, "trellis": trellis, "suh": suh, "svh": svh,
                       "tb": len(trellis_raw), "vb": len(suh_raw) + len(svh_raw), "bb": len(blob)}
    w = ModelWriter(str(path))
    w.add_parts("gguf", [b"\x01" * 64], 4096)
    offs = w.add_parts("stq", blobs, 256)
    layout = (
        f"# {V.STQ_FORMAT}\n"
        f"# codebook={V.STQ_CODEBOOK} tile_order=pair_major hadamard={V.STQ_HAD} digest={V.STQ_DIGEST}\n"
        "# name type_id rows K rate_n trellis_bytes vec_bytes blob_bytes offset\n"
    )
    meta_tensors: dict[str, dict] = {}
    stq_tensor_meta: dict[str, dict] = {}
    for (name, rows, kk, n), off in zip(specs, offs):
        info = infos[name]
        tid = V.pair1_type_id(n)
        layout += f"{name} {tid} {rows} {kk} {n} {info['tb']} {info['vb']} {info['bb']} {off}\n"
        meta_tensors[name] = {
            "type": "STQ_PAIR1", "type_id": tid, "shape": [kk, rows], "bytes": info["bb"],
            "offset": off, "section": "stq", "how": "stq_pair1", "rate_n": n,
        }
        stm = {"blob_sha256": hashlib.sha256(info["blob"]).hexdigest()}
        if dequant_sha is not None:
            stm["dequant_sha256"] = dequant_sha
        stq_tensor_meta[name] = stm
    w.add_bytes("stq.layout", layout.encode())
    if extra_section:
        w.add_bytes(extra_section, b"# experts v8: (n_expert 1, total 0)\n")
    meta = {
        "format": "basalt",
        "version": 2,
        "arch": "museglimmer",
        "gguf_kv": {
            "museglimmer.block_count": 52,
            "museglimmer.embedding_length": 6656,
            "museglimmer.feed_forward_length": 19968,
            "museglimmer.attention.head_count": 32,
            "museglimmer.attention.head_count_kv": 2,
            "museglimmer.attention.key_length": 128,
            "museglimmer.attention.sliding_window": 2048,
            "museglimmer.vocab_size": 202048,
        },
        "tensors": meta_tensors,
        "stq": {
            "format": V.STQ_FORMAT,
            "codebook": V.STQ_CODEBOOK,
            "codebook_digest": V.STQ_DIGEST,
            "tile_order": "pair_major",
            "hadamard": V.STQ_HAD,
            "tensors": stq_tensor_meta,
        },
    }
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
    w.close()
    return infos


class VerifyMuseglimmerStqTest(unittest.TestCase):
    def test_stage1_passes(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p)
            rep = V.verify(p)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["stq_tensors"], 1)
            self.assertIsNone(rep["dequant"])

    def test_attn_qgkv_invariant(self):
        V._check_attn_qgkv_invariant("blk.0.attn_qgkv.weight", 8704, 6656, 40)
        with self.assertRaises(V.VerifyError):
            V._check_attn_qgkv_invariant("blk.0.attn_qgkv.weight", 8705, 6656, 40)
        with self.assertRaises(V.VerifyError):
            V._check_attn_qgkv_invariant("blk.0.attn_qgkv.weight", 8704, 6656, 41)

    def test_byte_flip_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            info = make_pack(p)
            from model_file import ModelFile
            mf = ModelFile(str(p))
            stq_off, stq_size, _ = mf.sections["stq"]
            raw = bytearray(p.read_bytes())
            # flip a byte inside the stq section's trellis
            raw[stq_off + 10] ^= 0xFF
            p.write_bytes(raw)
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_experts_layout_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p, extra_section="experts.layout")
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_unsupported_projection_name_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p, specs=[("blk.0.ffn_w1.weight", ROWS, K, N)])
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_layer_outside_geometry_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p, specs=[("blk.52.attn_output.weight", ROWS, K, N)])
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_noncanonical_layer_index_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            make_pack(p, specs=[("blk.00.attn_output.weight", ROWS, K, N)])
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_projection_shape_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "p.basalt"
            # attn_output must be E x qd = 6656 x 4096 from the gguf_kv geometry, not the attn_qgkv shape.
            make_pack(p, specs=[("blk.0.attn_output.weight", 8704, 6656, N)])
            with self.assertRaises(V.VerifyError):
                V.verify(p)

    def test_ffn_all_or_none(self):
        gate = ("blk.0.ffn_gate.weight", 19968, 6656, N)
        up = ("blk.0.ffn_up.weight", 19968, 6656, N)
        down = ("blk.0.ffn_down.weight", 6656, 19968, N)
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            # gate + up without down: rejected.
            p = d / "a.basalt"
            make_pack(p, specs=[gate, up])
            with self.assertRaises(V.VerifyError):
                V.verify(p)
            # All three: accepted.
            p = d / "b.basalt"
            make_pack(p, specs=[gate, up, down])
            self.assertTrue(V.verify(p)["ok"])

    def test_dequant_sha256_compared(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            p = d / "p.basalt"
            make_pack(p)
            ck = d / "bf16"
            ck.mkdir()
            rng = np.random.default_rng(3)
            ref = rng.standard_normal((ROWS, K)).astype(np.float32)
            # BF16 bits (truncate mantissa)
            bf16 = (ref.view(np.uint32) >> 16).astype("<u2")
            write_safetensors(
                ck / "model.safetensors",
                {"model.language_model.layers.0.self_attn.o_proj.weight": ("BF16", [ROWS, K], bf16.tobytes())},
            )
            good = V.verify(p, checkpoint=ck)["dequant"][0]["dequant_sha256"]
            # A matching meta.stq dequant_sha256 passes.
            p2 = d / "p2.basalt"
            make_pack(p2, dequant_sha=good)
            self.assertEqual(V.verify(p2, checkpoint=ck)["dequant"][0]["dequant_sha256"], good)
            # A mismatching one is rejected.
            p3 = d / "p3.basalt"
            make_pack(p3, dequant_sha=("0" if good[0] != "0" else "1") + good[1:])
            with self.assertRaises(V.VerifyError):
                V.verify(p3, checkpoint=ck)

    def test_stage2_dequant_against_bf16(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            p = d / "p.basalt"
            make_pack(p)
            ck = d / "bf16"
            ck.mkdir()
            rng = np.random.default_rng(3)
            ref = rng.standard_normal((ROWS, K)).astype(np.float32)
            # BF16 bits (truncate mantissa)
            bf16 = (ref.view(np.uint32) >> 16).astype("<u2")
            write_safetensors(
                ck / "model.safetensors",
                {"model.language_model.layers.0.self_attn.o_proj.weight": ("BF16", [ROWS, K], bf16.tobytes())},
            )
            rep = V.verify(p, checkpoint=ck)
            self.assertEqual(len(rep["dequant"]), 1)
            m = rep["dequant"][0]
            self.assertTrue(np.isfinite(m["nmse"]) and np.isfinite(m["cos"]) and np.isfinite(m["norm_ratio"]))
            self.assertGreater(m["nmse"], 0.0)


if __name__ == "__main__":
    unittest.main()
