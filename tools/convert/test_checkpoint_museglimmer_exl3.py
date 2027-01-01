"""End-to-end tests for tools/convert/checkpoint_museglimmer_exl3.py: the mini Muse Glimmer release and drafter of the NVFP4
tests with random EXL3 matrices in place of the NVFP4 ones, converted with convert.py --exl3 and checked against the
checkpoints' bytes and exl3.py's decoder."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer_exl3 as GX  # noqa: E402
import convert_job  # noqa: E402
import exl3 as X  # noqa: E402
import exl3_checkpoint as E  # noqa: E402
import model_sections as S  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import test_checkpoint_museglimmer_drafter as TD  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

RATES = (3, 4, 5, 6, 7, 8)   # half bits per weight


def to_exl3(d: pathlib.Path, tens: dict, file: str) -> dict:
    """Rewrite the mini release in `d` as an EXL3 checkpoint with a BF16 embedding; its tensors."""
    rng = np.random.default_rng(3)
    out, i = {}, 0

    def matrix(stem, k, rows):
        nonlocal i
        R = (rows + 127) // 128 * 128
        k2 = 4 if stem == "lm_head" else RATES[i % len(RATES)]
        i += 1
        shape = (k // 16, R // 16, 8 * k2)
        out[stem + ".trellis"] = ("I16", shape, rng.integers(0, 1 << 16, shape, np.uint16).tobytes())
        for part, n in (("suh", k), ("svh", R)):
            out[f"{stem}.{part}"] = ("F16", (n,), (rng.standard_normal(n) * 0.1).astype("<f2").tobytes())
        out[stem + ".mul1"] = ("I32", (), X.MUL1_MULT.to_bytes(4, "little"))

    for name, (dt, shape, raw) in tens.items():
        if name == T.TEXT + "embed_tokens.weight":
            out[name] = ("BF16", (T.V, T.H), rng.integers(0, 0x7F00, (T.V, T.H), np.uint16).tobytes())
        elif dt == "U8":
            matrix(name.removesuffix(".weight"), shape[1] * 2, shape[0])
        elif name.endswith("kernel_projection.weight"):
            matrix(name.removesuffix(".weight"), shape[1], shape[0])
        elif name == "candidate_selector.hidden_projection.weight":
            x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
            out[name] = ("F16", shape, x.astype("<f2").tobytes())
        elif not name.endswith(("weight_scale", "weight_scale_2", "input_scale")):
            out[name] = (dt, shape, raw)
    T.write_safetensors(d / file, out)
    cfg = json.loads((d / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "exl3", "codebook": "mul1"}
    (d / "config.json").write_text(json.dumps(cfg))
    return out


def run(*args):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args)], capture_output=True, text=True)


class MuseGlimmerExl3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = pathlib.Path(tmp.name)
        cls.rel, cls.draft, cls.pack = cls.d / "rel", cls.d / "draft", cls.d / "mini.basalt"
        cls.rel.mkdir()
        cls.draft.mkdir()
        cls.src = to_exl3(cls.rel, T.Release(cls.rel).tens, "model-00001-of-00001.safetensors")
        with mock.patch.multiple(TD, DL=5, GROUP=8):   # 128 kernel outputs: a whole Hadamard block
            cls.dsrc = to_exl3(cls.draft, TD.Drafter(cls.draft).tens, "model.safetensors")
        r = run("--exl3", cls.rel, "--drafter", cls.draft, "--out", cls.pack)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))
        cls.gguf = bytes(cls.m.read("gguf"))

    def tensor(self, name):
        t = self.meta["tensors"][name]
        return self.gguf[t["offset"]:t["offset"] + t["bytes"]], t

    @staticmethod
    def weight(src, stem):
        tr, su, sv = (src[f"{stem}.{p}"] for p in ("trellis", "suh", "svh"))
        return X.weight(np.frombuffer(tr[2], "<u2").reshape(tr[1]), np.frombuffer(su[2], "<f2"), np.frombuffer(sv[2], "<f2"))

    def test_every_matrix_is_the_checkpoints_bytes(self):
        pairs = {"output": "lm_head"}
        for l in range(T.L):
            for a, b in (("attn_q", "self_attn.q_proj"), ("attn_gate", "self_attn.gate_proj"), ("attn_k", "self_attn.k_proj"),
                         ("attn_v", "self_attn.v_proj"), ("attn_output", "self_attn.o_proj"), ("ffn_gate", "mlp.gate_proj"),
                         ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj")):
                pairs[f"blk.{l}.{a}"] = f"{T.TEXT}layers.{l}.{b}"
        for dst, stem in pairs.items():
            raw, t = self.tensor(dst + ".weight")
            shape = self.src[stem + ".trellis"][1]
            self.assertEqual(raw, b"".join(self.src[f"{stem}.{p}"][2] for p in ("trellis", "suh", "svh")), dst)
            self.assertEqual((t["type_id"], t["shape"]),
                             (160 + shape[2] // 8, [shape[0] * 16, T.V if dst == "output" else shape[1] * 16]))
        self.assertEqual(self.tensor("token_embd.weight")[0], self.src[T.TEXT + "embed_tokens.weight"][2])
        self.assertEqual({t["type_id"] for t in self.meta["tensors"].values()}, {0, 30, *range(163, 169)})

    def target_dir(self, name):
        d = self.d / name
        d.mkdir()
        for p in self.rel.iterdir():
            if p.suffix != ".safetensors":
                (d / p.name).write_bytes(p.read_bytes())
        return d

    def check_embedding_batches(self, ck, expected):
        with mock.patch.object(GX, "VALUES_PER_JOB", 128 * T.H):
            plan = GX.Plan(ck, T.M.Geometry(ck, exl3=True))
            stream = next(fn() for name, _, _, _, _, fn, _ in plan.items if name == "token_embd.weight")
            chunks = list(stream.chunks)
        self.assertEqual([len(c) for c in chunks], [2 * T.H * n for n in (128, 128, T.V - 256)])
        self.assertEqual(b"".join(chunks), expected)

    def test_single_file_ring_embeddings_and_two_bit_head(self):
        d = self.target_dir("single")
        src = self.src.copy()
        stem = T.TEXT + "embed_tokens"
        del src[stem + ".weight"]
        rng = np.random.default_rng(7)
        rows = rng.integers(0, 1 << 16, (T.V, 1 + 16 * 4), dtype="<u2")
        rows[:, 0] = rng.uniform(0.01, 0.1, T.V).astype("<f2").view("<u2")
        signs = rng.choice([-1, 1], (1, X.RING)).astype("<f2")
        src[stem + ".trellis"] = ("I16", rows.shape, rows.tobytes())
        src[stem + ".signs"] = ("F16", signs.shape, signs.tobytes())
        T.write_safetensors(d / "model.safetensors", src)

        pack = self.d / "single.basalt"
        r = run("--exl3", d, "--out", pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        m = ModelFile(str(pack))
        tensors = json.loads(m.read("meta"))["tensors"]
        data = m.read("gguf")
        emb = tensors["token_embd.weight"]
        self.assertEqual((emb["type_id"], emb["shape"]), (30, [T.H, T.V]))
        expected = S.bf16_bytes(X.embedding_rows(rows, signs), "F32")
        self.assertEqual(data[emb["offset"]:emb["offset"] + emb["bytes"]], expected)
        head = tensors["output.weight"]
        self.assertEqual((head["type_id"], head["shape"]), (164, [T.H, T.V]))
        self.assertEqual(data[head["offset"]:head["offset"] + head["bytes"]],
                         b"".join(src["lm_head." + key][2] for key in ("trellis", "suh", "svh")))
        r = run("--exl3", d, "--verify", pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        self.check_embedding_batches(E.Exl3Checkpoint(d, single=True), expected)

    def test_f16_embedding_batches_and_dry_run(self):
        d = self.target_dir("f16")
        name = T.TEXT + "embed_tokens.weight"
        rows = np.random.default_rng(42).standard_normal((T.V, T.H)).astype("<f2")
        T.write_safetensors(d / "model-00001-of-00002.safetensors", {name: ("F16", rows.shape, rows.tobytes())})
        T.write_safetensors(d / "model-00002-of-00002.safetensors", {k: v for k, v in self.src.items() if k != name})
        ck = E.Exl3Checkpoint(d)
        self.check_embedding_batches(ck, S.bf16_bytes(rows, "F16"))

        pack = self.d / "f16.basalt"
        r = run("--exl3", d, "--out", pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = run("--exl3", d, "--verify", pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        m = ModelFile(pack)
        args = types.SimpleNamespace(exl3=d, drafter=None, out=d / "dry.basalt", dry_run=True, verify=None, name=None)
        report = io.StringIO()
        raw = ck.raw

        def guarded_raw(key):
            self.assertNotEqual(key, name)
            return raw(key)

        with (
            mock.patch.object(E, "Exl3Checkpoint", return_value=ck),
            mock.patch.object(ck, "raw", guarded_raw),
            mock.patch.object(GX, "read", side_effect=AssertionError("read tensor data")),
            mock.patch.object(GX.GG, "bf16", side_effect=AssertionError("converted rows")),
            contextlib.redirect_stdout(report),
        ):
            GX.build(args, convert_job.Job, mock.Mock(side_effect=AssertionError("read shard fingerprint")), self.fail)
        for section in m.names():
            off, size = m.section(section)
            self.assertRegex(report.getvalue(), rf" {section} +{off} +{size}\n")
        self.assertFalse(args.out.exists())

    def test_layer_norms_are_folded_and_the_final_one_is_not(self):
        for name, src, bias in (("blk.1.post_ffw_norm.weight", T.TEXT + "layers.1.post_feedforward_layernorm.weight", 1),
                                ("output_norm.weight", T.TEXT + "norm.weight", 0)):
            w = (np.frombuffer(self.src[src][2], "<u2").astype("<u4") << 16).view("<f4")
            np.testing.assert_array_equal(np.frombuffer(self.tensor(name)[0], "<f4"), np.float32(bias) + w)

    def test_fc_slices_add_up(self):
        whole = self.weight(self.dsrc, "fc")
        for j in range(len(TD.TARGETS)):
            raw, t = self.tensor(f"dflash.fc.{j}.weight")
            K, R = t["shape"]
            words = 8 * (t["type_id"] - 160)
            n = K * R * words // 256
            u = np.frombuffer(raw, "<u2")
            w = X.weight(u[:n].reshape(K // 16, R // 16, words), u[n:n + K].view("<f2"), u[n + K:].view("<f2"))
            np.testing.assert_array_equal(w, whole[j * K:(j + 1) * K])

    def test_five_drafter_layers_keep_their_projections(self):
        self.assertEqual(self.meta["gguf_kv"]["museglimmer.dflash.block_count"], 5)
        for layer in range(5):
            for dst, src in (("attn_q", "self_attn.q_proj"), ("ffn_down", "mlp.down_proj"),
                             ("ffn_conv", "mlp_conv.kernel_projection")):
                raw, t = self.tensor(f"dflash.blk.{layer}.{dst}.weight")
                stem = f"layers.{layer}.{src}"
                self.assertIn(t["type_id"], range(163, 169))
                self.assertEqual(raw, b"".join(self.dsrc[stem + "." + k][2] for k in ("trellis", "suh", "svh")), stem)

    def test_metadata_has_no_vision(self):
        kv = self.meta["gguf_kv"]
        self.assertTrue(kv["museglimmer.native_gguf"] and kv["museglimmer.native_exl3"])
        self.assertEqual((kv["museglimmer.dflash.target_layers"], kv["museglimmer.dflash.conv_group"]), (TD.TARGETS, 8))
        self.assertFalse([k for k in kv if ".vision." in k])

    def test_verify_and_dry_run(self):
        args = ("--exl3", self.rel, "--drafter", self.draft)
        r = run(*args, "--verify", self.pack)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotEqual(run("--exl3", self.rel, "--verify", self.pack).returncode, 0)
        bad = self.d / "bad.basalt"
        data = bytearray(self.pack.read_bytes())
        t = self.meta["tensors"]["blk.1.ffn_up.weight"]
        data[self.m.at("gguf")[1] + t["offset"] + 5] ^= 1
        bad.write_bytes(data)
        self.assertNotEqual(run(*args, "--verify", bad).returncode, 0)
        r = run(*args, "--out", self.d / "dry.basalt", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, rf"gguf +\d+ +{len(self.gguf)}\n")
        self.assertFalse((self.d / "dry.basalt").exists() or list(self.d.glob("*.partial")))

    def test_verify_rejects_rechecksummed_sections(self):
        for section, field in (("tokenizer/vocab.json", None), ("meta", "checkpoint"), ("meta", "drafter")):
            with self.subTest(section=section, field=field):
                bad = self.d / "repacked.basalt"
                w = ModelWriter(bad)
                for key in self.m.names():
                    data = self.m.read(key)
                    if key == section:
                        obj = json.loads(data)
                        if field:
                            obj[field]["config_sha256"] = "0" * 64
                        else:
                            obj["changed"] = T.V
                        data = json.dumps(obj).encode()
                    w.add_bytes(key, data)
                w.close()
                m = ModelFile(bad)
                self.assertTrue(all(m.verify(key) for key in m.names()))
                r = run("--exl3", self.rel, "--drafter", self.draft, "--verify", bad)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(section, r.stderr)

    def test_refusals(self):
        def change(name, value):
            with tempfile.TemporaryDirectory() as tmp:
                d = pathlib.Path(tmp)
                for p in self.rel.iterdir():
                    (d / p.name).write_bytes(p.read_bytes())
                T.write_safetensors(d / "model-00001-of-00001.safetensors", {**self.src, name: value})
                r = run("--exl3", d, "--out", d / "x.basalt")
                self.assertFalse((d / "x.basalt").exists() or list(d.glob("*.partial")))
                return r.returncode, r.stderr
        for name, value, message in (
                ("lm_head.mul1", ("I32", (), b"\1\0\0\0"), "mul1 codebook"),
                ("lm_head.svh", ("F16", (T.V,), bytes(2 * T.V)), "lm_head.svh is F16"),
                ("lm_head.suh", ("F16", (T.H,), b"\0\x7c" * T.H), "non-finite"),
                (T.TEXT + "layers.0.extra", ("F16", (1,), b"\0\0"), "no pack counterpart")):
            code, err = change(name, value)
            self.assertNotEqual(code, 0, name)
            self.assertIn(message, err)
        r = run("--exl3", self.rel, "--sections-from", self.pack, "--out", self.d / "y.basalt")
        self.assertEqual(r.returncode, 2, r.stderr)


if __name__ == "__main__":
    unittest.main()
