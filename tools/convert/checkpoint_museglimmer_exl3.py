"""A museglimmer pack from an EXL3 checkpoint of Muse Glimmer 1.5 (ExLlamaV3's safetensors, the format in exl3.py), for
tools/convert/convert.py --exl3 DIR.  The text model; with --drafter DIR also its DFlash 2 drafter, an EXL3 checkpoint too.

  token_embd.weight     BF16 as stored, rounded from F16 or decoded from EXL3 rings
  output.weight, blk.L.attn_q / attn_gate / attn_k / attn_v / attn_output / ffn_gate / ffn_up / ffn_down.weight
                        EXL3 (type 160 + 2 K, K the bits per weight), shape [k, rows].  The bytes:
                          trellis  uint16 [k/16][R/16][16 K]  as stored
                          suh      fp16 [k]                   as stored
                          svh      fp16 [R]                   as stored
                        R is `rows` rounded up to whole 128-output Hadamard blocks.  Only the output head is padded: a
                        product computes all R outputs and keeps the first `rows`.
  norms                 F32 factors: 1 + w for a layer's four centered norms, w for output_norm
  dflash.*              checkpoint_museglimmer_drafter.py's names.  q, k, v, output and the MLP EXL3 as above; fc.J the
                        inputs J H .. (J + 1) H of fc, with their part of suh and all of svh, so the slices' outputs add up
                        to fc's; EXL3 kernel projections when present, the remaining vectors and tables BF16

The checkpoint keeps the rotary halves of a head apart, as the engine reads them: no row moves.  Needs numpy.
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np

import checkpoint_museglimmer as M
import checkpoint_museglimmer_drafter as D
import exl3 as X
import exl3_checkpoint as E
import model_sections as S
import museglimmer_gguf as GG
from checkpoint_file import VALUES_PER_JOB
from model_file import COPY_CHUNK, Stream

A = M.ARCH + "."
TYPES = range(163, 169)          # 1.5 to 4 bits per weight in half-bit steps


def read(ck, name, start=0, size=None, chunk_size=COPY_CHUNK):
    """`size` bytes of a tensor from byte `start`, in chunks."""
    p, off, _, _, n = ck.t[name]
    left = n - start if size is None else size
    with open(p, "rb") as f:
        f.seek(off + start)
        while left > 0:
            b = f.read(min(chunk_size, left))
            if not b:
                raise S.ConvertError(f"{name}: {p.name} ends early")
            left -= len(b)
            yield b


class Plan:
    """The pack's tensors as checkpoint_museglimmer.write_pack takes them; `dck` is the drafter's checkpoint."""

    def __init__(self, ck, g, dck=None):
        self.items, self.used, self.dg = [], {}, None
        self.text(ck, g)
        self.all_used(ck, [k for k in ck.t if k.startswith((M.TEXT, "lm_head"))])
        if dck is not None:
            self.dg = D.DrafterGeometry(dck, ck, exl3=True)
            self.drafter(dck)
            self.all_used(dck, dck.t)

    def all_used(self, ck, names):
        left = [k for k in names if k not in self.used[ck.dir]]
        if left:
            raise S.ConvertError(f"{ck.dir.name}: tensors with no pack counterpart: " + ", ".join(left[:8]))

    def need(self, ck, name, dtype, shape):
        ck.need(name, dtype, shape)
        self.used.setdefault(ck.dir, set()).add(name)

    def add(self, name, type_name, tid, ne, size, chunks, how):
        self.items.append((name, type_name, tid, ne, size, lambda: Stream(size, chunks()), how))

    def text(self, ck, g):
        h, qd, kd = g.h, g.n_head * g.hd, g.n_kv * g.hd
        self.embedding(ck, g.n_vocab, h)
        self.exl3(ck, "output.weight", "lm_head", h, g.n_vocab, pad=True)
        self.norm(ck, "output_norm.weight", M.TEXT + "norm.weight", h, 0.0)
        for l in range(g.n_layers):
            L, b = f"{M.TEXT}layers.{l}.", f"blk.{l}."
            for dst, src in (("attn_norm", "input_layernorm"), ("post_attention_norm", "post_attention_layernorm"),
                             ("ffn_norm", "pre_feedforward_layernorm"), ("post_ffw_norm", "post_feedforward_layernorm")):
                self.norm(ck, f"{b}{dst}.weight", f"{L}{src}.weight", h, 1.0)
            for dst, src, k, rows in (("attn_q", "self_attn.q_proj", h, qd), ("attn_gate", "self_attn.gate_proj", h, qd),
                                      ("attn_k", "self_attn.k_proj", h, kd), ("attn_v", "self_attn.v_proj", h, kd),
                                      ("attn_output", "self_attn.o_proj", qd, h), ("ffn_gate", "mlp.gate_proj", h, g.ff),
                                      ("ffn_up", "mlp.up_proj", h, g.ff), ("ffn_down", "mlp.down_proj", g.ff, h)):
                self.exl3(ck, f"{b}{dst}.weight", L + src, k, rows)

    def embedding(self, ck, vocab, h):
        stem = M.TEXT + "embed_tokens"
        tr, sg = stem + ".trellis", stem + ".signs"
        if tr not in ck.t and sg not in ck.t:
            self.small(ck, "token_embd.weight", stem + ".weight", [vocab, h])
            return

        groups, remainder = divmod(h, X.RING)
        if remainder:
            raise S.ConvertError(f"{stem}: width {h} is not whole rings of {X.RING} values")
        self.need(ck, sg, "F16", [groups, X.RING])
        self.need(ck, tr, "I16", None)
        path, offset, _, shape, _ = ck.t[tr]
        if len(shape) != 2 or shape[0] != vocab:
            raise S.ConvertError(f"{tr}: expected {vocab} embedding rows, got {shape}")
        try:
            X.ring_bits(shape[1], groups)
        except X.Exl3Error as e:
            raise S.ConvertError(f"{tr}: {e}") from None

        def chunks():
            signs = ck.raw(sg).view("<f2").reshape(groups, X.RING)
            if not np.isfinite(signs).all():
                raise S.ConvertError(f"{sg} has a non-finite value")
            rows = np.memmap(path, dtype="<u2", mode="r", offset=offset, shape=tuple(shape))
            step = max(1, VALUES_PER_JOB // h)
            for start in range(0, vocab, step):
                values = X.embedding_rows(rows[start:start + step], signs)
                if not np.isfinite(values).all():
                    raise S.ConvertError(f"{tr}: non-finite embedding in rows {start}..{start + len(values) - 1}")
                yield GG.bf16(values)

        self.add("token_embd.weight", "BF16", 30, [h, vocab], 2 * vocab * h, chunks, "exl3_rows_to_bf16")

    def drafter(self, ck):
        g = self.dg
        h, qd, kd = g.h, g.n_head * g.hd, g.n_kv * g.hd
        for j in range(len(g.targets)):
            self.exl3(ck, f"dflash.fc.{j}.weight", "fc", h, h, part=(j, len(g.targets)))
        shapes = {"selector.hidden.weight": [g.rank, h], "selector.pred": [g.vocab, g.rank], "selector.succ": [g.vocab, g.rank],
                  "attn_q_norm.weight": [g.hd], "attn_k_norm.weight": [g.hd],
                  "attn_conv.base": [g.conv_kernel, 2, h], "ffn_conv.base": [g.conv_kernel, 2, h],
                  "attn_conv.weight": [2 * g.conv_kernel * (h // g.conv_group), h],
                  "ffn_conv.weight": [2 * g.conv_kernel * (h // g.conv_group), h]}
        for dst, src in D.GLOBAL_BF16.items():
            self.small(ck, dst, src, shapes.get(dst.removeprefix("dflash."), [h]))
        for l in range(g.layers):
            for dst, src in D.LAYER_BF16.items():
                self.small(ck, f"dflash.blk.{l}.{dst}", f"layers.{l}.{src}", shapes.get(dst, [h]))
            for dst, src in D.FP4.items():
                k, rows = {"attn_q": (h, qd), "attn_k": (h, kd), "attn_v": (h, kd), "attn_output": (qd, h),
                           "ffn_gate": (h, g.ff), "ffn_up": (h, g.ff), "ffn_down": (g.ff, h)}[dst]
                self.exl3(ck, f"dflash.blk.{l}.{dst}.weight", f"layers.{l}.{src}", k, rows)

    def check_parts(self, ck, stem, k, R):
        """Validate an EXL3 matrix and return its bitrate in half bits."""
        for part in E.PARTS:
            if f"{stem}.{part}" not in ck.t:
                raise S.ConvertError(f"{ck.dir.name}: no tensor {stem}.{part}")
        shape = ck.t[stem + ".trellis"][3]
        try:
            k2 = X.k2_of_words(shape[2] if len(shape) == 3 else 0)
        except X.Exl3Error as e:
            raise S.ConvertError(f"{stem}: {e}") from None
        if k % X.HAD or R % X.HAD:
            raise S.ConvertError(f"{stem}: {k} x {R} is not whole {X.HAD}-value Hadamard blocks")
        self.need(ck, stem + ".trellis", "I16", [k // 16, R // 16, 8 * k2])
        self.need(ck, stem + ".mul1", "I32", [])      # Exl3Checkpoint compared its value with X.MUL1_MULT
        for part, n in (("suh", k), ("svh", R)):
            self.need(ck, f"{stem}.{part}", "F16", [n])
            if not np.isfinite(ck.raw(f"{stem}.{part}").view("<f2")).all():
                raise S.ConvertError(f"{stem}.{part} has a non-finite value")
        return k2

    def exl3(self, ck, name, stem, k, rows, pad=False, part=(0, 1)):
        """Inputs part[0] k .. (part[0] + 1) k of the EXL3 matrix `stem`, which has part[1] k inputs."""
        R = M.pad128(rows) if pad else rows
        j, n = part
        k2 = self.check_parts(ck, stem, n * k, R)
        tid = E.TYPE_BASE + k2
        if tid not in TYPES:
            raise S.ConvertError(f"{stem}: {k2 / 2:g} bits per weight; expected 1.5 to 4")
        tiles = k * R * k2 // 16

        def chunks():
            yield from read(ck, stem + ".trellis", j * tiles, tiles)
            yield from read(ck, stem + ".suh", 2 * j * k, 2 * k)
            yield from read(ck, stem + ".svh")
        self.add(name, f"EXL3_{k2 / 2:g}".replace(".", "_"), tid, [k, rows], tiles + 2 * (k + R), chunks,
                 "exl3_inputs" if n > 1 else "exl3_as_stored")

    def norm(self, ck, name, src, n, bias):
        self.need(ck, src, "BF16", [n])
        self.add(name, "F32", 0, [n], 4 * n, lambda: [(ck.values(src) + np.float32(bias)).astype("<f4").tobytes()],
                 "one_plus_w" if bias else "widened")

    def small(self, ck, name, src, shape):
        """Store convolution projections in their original format and uncompressed tensors in BF16."""
        stem = src.removesuffix(".weight")
        ne, size = shape[::-1], 2 * int(np.prod(shape))
        if stem + ".trellis" in ck.t:
            if not name.endswith("_conv.weight"):
                raise S.ConvertError(f"{name}: expected an uncompressed tensor")
            rows, k = shape
            self.exl3(ck, name, stem, k, rows)
        elif src in ck.t and ck.t[src][2] == "F16":
            self.need(ck, src, "F16", shape)

            def chunks():
                width = shape[-1]
                step = max(1, VALUES_PER_JOB // width)
                for block in read(ck, src, chunk_size=2 * width * step):
                    yield GG.bf16(np.frombuffer(block, "<f2"))

            self.add(name, "BF16", 30, ne, size, chunks, "f16_to_bf16")
        else:
            self.need(ck, src, "BF16", shape)
            self.add(name, "BF16", 30, ne, size, lambda: read(ck, src), "as_stored")


def build(a, Job, fingerprint, die) -> None:
    if a.out and pathlib.Path(a.out).exists() and not (a.force or a.dry_run):
        die(f"{a.out} exists (use --force to overwrite)")
    try:
        directory = pathlib.Path(a.exl3)
        single = (directory / "model.safetensors").is_file() and not any(directory.glob("model-*-of-*.safetensors"))
        ck = E.Exl3Checkpoint(a.exl3, single=single)
        g = M.Geometry(ck, exl3=True)
        dck = E.Exl3Checkpoint(a.drafter, single=True) if a.drafter else None
        plan = Plan(ck, g, dck)
        name = a.name or "Muse Glimmer 1.5 30B EXL3"
        kv = {**M.model_kv(ck, g, name, plan.dg), A + "native_gguf": True, A + "native_exl3": True}

        def shard_fingerprint(path):
            # A fingerprint can span embedding rows. Only its hex length matters for the dry run.
            return "0" * 64 if a.dry_run else fingerprint(path)

        meta = {"format": "basalt", "version": 2, "name": name, "arch": M.ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": shard_fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv, "license": {"name": "Apache-2.0"},
                "checkpoint": {"dir": ck.dir.resolve().name,
                               "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                               "exl3": "type 160 + 2 K: the trellis [k/16][R/16][16 K] uint16, suh [k] and svh [R] fp16, as "
                                       "stored; R the rows rounded up to a multiple of 128",
                               "norms": "F32 factors: 1 + w for a layer's norms, w for output_norm"}}
        if dck is not None:
            meta["drafter"] = {**D.record(dck, shard_fingerprint),
                               "bits": "dflash.*: fc (cut by inputs), q, k, v, o and the MLP EXL3 as stored; the convolutions' "
                                       "kernel projections as stored; the rest BF16"}
        if a.verify:
            GG.verify(a.verify, plan.items, meta)
        else:
            M.write_pack(a, Job, die, kv, plan.items, lambda tens: dict(meta, tensors=tens))
    except (S.ConvertError, OSError, ValueError, KeyError) as e:
        die(f"Muse Glimmer EXL3: {e}")
