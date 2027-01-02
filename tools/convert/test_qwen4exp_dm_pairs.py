"""Shift-left gate for the Qwen4exp device-planned MoE tail: every expert format pair a Qwen4 MoE conversion is
allowed to emit must be listed in DM_PAIRS (mixed gate/up triples in DM_MIX) in dec_moe_experts.cuh, parsed from
the source, and the converter warns (non-fatally) at conversion time when a GGUF's expert layout names a
combination the kernels do not cover. Zero-inference: reads the header and converts a tiny synthetic GGUF.

    python3 -m unittest discover -s tools/convert -p 'test_qwen4exp_dm_pairs.py'
    python3 -m pytest tools/convert/test_qwen4exp_dm_pairs.py
"""
import argparse
import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
import qwen4exp_dm_pairs as DM  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


def remove_pair(text: str, g: int, d: int) -> str:
    token = f"X({g}, {d})"
    if token not in text:
        raise AssertionError(f"{token} not in the DM_* macros")
    return text.replace(token, "")


class DmPairsHeaderTest(unittest.TestCase):
    """The parsed kernel lists against the converter's allowed pair set."""

    def test_ud_iq3xxs_pair_and_checkpoint_pairs_are_parsed(self):
        gate = DM.parse_gate()
        for pair in ((21, 23), (40, 40), (46, 46), (8, 8), (18, 23)):
            self.assertIn(pair, gate.pairs)
        self.assertTrue(gate.gu_formats and gate.d_formats and gate.mix_gu_formats and gate.mix)
        # every listed combination's formats are parsed too: catches a macro the parser missed (e.g. DM_GU_FMTS)
        for g, d in gate.pairs:
            self.assertIn(g, gate.gu_formats, (g, d))
            self.assertIn(d, gate.d_formats, (g, d))
        for g, u, d in gate.mix:
            self.assertIn(g, gate.gu_formats, (g, u, d))
            self.assertIn(u, gate.gu_formats, (g, u, d))
            self.assertIn(d, gate.d_formats, (g, u, d))
            self.assertIn((g, u), gate.mix_gu_formats, (g, u, d))

    def test_every_converter_allowed_pair_is_in_dm_pairs(self):
        gate = DM.parse_gate()
        self.assertEqual(DM.missing_pairs(gate), set(),
                         "converter-allowed expert pairs missing from DM_PAIRS: "
                         f"{sorted(DM.missing_pairs(gate))}")
        self.assertEqual(DM.missing_mix(gate), set(),
                         "converter-allowed expert mixes missing from DM_MIX: "
                         f"{sorted(DM.missing_mix(gate))}")
        for g, d in DM.CONVERTER_PAIRS:
            with self.subTest(pair=(g, d)):
                self.assertIn(g, gate.gu_formats)
                self.assertIn(d, gate.d_formats)

    def test_removing_any_covered_pair_from_dm_pairs_is_caught(self):
        text = DM.HEADER.read_text(encoding="utf-8")
        self.assertTrue("X(21, 23)" in text, "the UD-IQ3_XXS pair is no longer listed in dec_moe_experts.cuh")
        for g, d in sorted(DM.CONVERTER_PAIRS):
            with self.subTest(removed=(g, d)):
                broken = DM.parse_text(remove_pair(text, g, d))
                self.assertIn((g, d), DM.missing_pairs(broken),
                              f"test helper failed to notice the removal of X({g}, {d})")


class PreflightWarningTest(unittest.TestCase):
    """The warning message for expert layouts the device-planned MoE tail does not cover."""

    NAMES = ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight")

    def row(self, layer, gate_type, down_type, up_type=None, off=0, blob=100):
        """A model_sections.Experts.layout row (layer, gate, down, offset, blob, names, up)."""
        return (layer, gate_type, down_type, off, blob, self.NAMES, gate_type if up_type is None else up_type)

    def test_covered_uniform_and_mixed_layouts_warn_nothing(self):
        gate = DM.parse_gate()
        layout = [self.row(0, 21, 23), self.row(1, 18, 18), self.row(2, 12, 13, up_type=12),
                  self.row(3, 18, 18, up_type=23)]
        self.assertEqual(DM.uncovered(layout, gate), [])
        self.assertEqual(DM.warnings(layout, gate), [])
        out = io.StringIO()
        self.assertEqual(DM.warn_uncovered(layout, gate, file=out), [])
        self.assertEqual(out.getvalue(), "")

    def test_uncovered_uniform_pair_is_named(self):
        gate = DM.parse_gate()
        layout = [self.row(8, 2, 2), self.row(9, 2, 2), self.row(24, 2, 2)]
        bad = DM.uncovered(layout, gate)
        self.assertEqual(bad, [(8, 2, 2, 2), (9, 2, 2, 2), (24, 2, 2, 2)])
        lines = DM.warnings(layout, gate)
        self.assertEqual(len(lines), 1, lines)
        line = lines[0]
        self.assertIn("WARNING:", line)
        self.assertIn("pair (2, 2)", line)
        self.assertIn("not in DM_PAIRS", line)
        self.assertIn("Q4_0", line)
        self.assertIn("layers 8-9, 24", line)
        self.assertIn(DM.TAIL_OFF_NOTE, line)

    def test_uncovered_mixed_gate_up_is_named(self):
        bad_row = self.row(4, 21, 23, up_type=23)       # gate IQ3_S (21), up IQ4_XS (23), down IQ4_XS (23)
        lines = DM.warnings([bad_row], DM.parse_gate())
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("mix (21, 23, 23)", lines[0])
        self.assertIn("not in DM_MIX", lines[0])
        self.assertIn("IQ3_S", lines[0])
        self.assertIn("IQ4_XS", lines[0])
        self.assertIn(DM.TAIL_OFF_NOTE, lines[0])

    def test_checkpoint_layout_without_up_type_reads_gate_as_up(self):
        rows = [(0, 40, 40, 0, 100), (1, 2, 2, 0, 100)]   # CheckpointExperts.layout is 5 fields
        bad = DM.uncovered(rows, DM.parse_gate())
        self.assertEqual(bad, [(1, 2, 2, 2)])

    def test_removed_ud_iq3xxs_pair_warns_with_the_tail_off_note(self):
        text = DM.HEADER.read_text(encoding="utf-8")
        broken = DM.parse_text(remove_pair(text, 21, 23))
        layout = [self.row(0, 18, 21), self.row(8, 21, 23), self.row(16, 21, 12)]
        lines = DM.warnings(layout, broken)
        self.assertTrue(any("pair (21, 23)" in line and "not in DM_PAIRS" in line and DM.TAIL_OFF_NOTE in line
                            for line in lines), lines)


class ConverterPreflightTest(unittest.TestCase):
    """A real GGUF -> pack conversion prints the warning (never fatal) and stays quiet for a covered pair."""

    def gguf(self, path: Path, type_name: str, block_bytes: int):
        rng = np.random.default_rng(7)
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("qwen4exp.block_count", 2, "u32")
        g.add("qwen4exp.embedding_length", 64, "u32")
        g.add("qwen4exp.ssm.state_size", 8, "u32")
        g.add("qwen4exp.ssm.group_count", 2, "u32")
        g.add("qwen4exp.ssm.time_step_rank", 4, "u32")
        g.add("qwen4exp.hyper_connection.low_rank", 6, "u32")
        g.add("qwen4exp.hyper_connection.count", 4, "u32")
        g.add("tokenizer.ggml.tokens", ["<a>", "<b>"])
        g.add("tokenizer.chat_template", "{{ x }}")
        router = rng.standard_normal((64, 2)).astype(np.float32)
        router = ((router.view(np.uint32) >> 16) << 16).view(np.float32)   # F32 values BF16 holds exactly
        exps_bytes = bytes(block_bytes)      # per-expert shape [8, 4, 2] = 64 values = two blocks of 32
        for l in range(2):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", router)
            for role, shape in (("gate", [8, 4, 2]), ("up", [8, 4, 2]), ("down", [4, 8, 2])):
                g.add_raw(f"blk.{l}.ffn_{role}_exps.weight", shape, type_name, exps_bytes)
        return g.write(path)

    def run_convert(self, dirpath: Path, type_name: str, block_bytes: int):
        gguf = self.gguf(dirpath / "m-00001-of-00001.gguf", type_name, block_bytes)
        out = dirpath / "out.basalt"
        tok_dir = dirpath / "tok"
        tok_dir.mkdir()
        files = []
        for name, data in (("tokenizer.json", b"{}"), ("vocab.json", b'{"<a>":0,"<b>":1}'), ("merges.txt", b""),
                           ("token_type.json", b"[1,1]"), ("chat_template.jinja", b"{{ x }}")):
            p = tok_dir / name
            p.write_bytes(data)
            files.append(p)
        args = argparse.Namespace(
            gguf=[str(gguf)], mmproj=None, hf_dir=None, dspark=None, dfly=None, out=str(out), mtp_source=None,
            mtp_dense=None, draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=True, force=True,
            sections_from=None, dry_run=False, workers=1, dense_q6k=False, nvfp4=False, checkpoint=None,
            dflash2=None, legacy_pack=False)
        stderr = io.StringIO()
        orig_exp = convert.export_tokenizer
        convert.export_tokenizer = lambda *_: files
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                convert.convert(args)
        finally:
            convert.export_tokenizer = orig_exp
        return out, stderr.getvalue()

    def test_uncovered_q4_0_experts_warn_and_conversion_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, err = self.run_convert(Path(tmp), "Q4_0", 2 * 18)
            self.assertTrue(out.exists(), "the warning must not fail the conversion")
            self.assertIn("pair (2, 2)", err)
            self.assertIn("not in DM_PAIRS", err)
            self.assertIn(DM.TAIL_OFF_NOTE, err)
            self.assertIn("layers 0-1", err)

    def test_covered_q8_0_experts_warn_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, err = self.run_convert(Path(tmp), "Q8_0", 2 * 34)
            self.assertTrue(out.exists())
            self.assertNotIn("qwen4exp experts:", err)


if __name__ == "__main__":
    unittest.main()
