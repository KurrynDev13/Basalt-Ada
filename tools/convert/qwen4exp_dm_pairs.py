"""The Qwen4exp device-planned MoE tail's expert format lists, parsed from the kernels' source, and the converter's
preflight check for them.

The engine runs the device-planned MoE tail (a faster decode path) only when every expert layer's formats are
listed in `src/models/qwen4exp/kernels/dec_moe_experts.cuh`: `DM_PAIRS` when gate and up share a type and `DM_MIX`
when they differ (`dm_formats_built`). `model_sections.Experts` copies a GGUF's expert tensor type ids verbatim, so
a conversion can emit a combination the kernels do not cover: the engine then keeps the tail off (`device-planned
MoE tail is off: an expert format the kernels do not cover`) and decodes slower. Parsing the header keeps the
converter warning and the offline test tied to the kernel source rather than a copy of the lists.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from gguf_reader import GGML_TYPES

HEADER = Path(__file__).resolve().parents[2] / "src" / "models" / "qwen4exp" / "kernels" / "dec_moe_experts.cuh"

# The expert format combinations a Qwen4 MoE conversion is allowed to emit: every uniform (gate/up, down) pair and
# every mixed (gate, up, down) triple the device-planned MoE tail is meant to cover. The converter copies GGUF
# type ids verbatim; this is the set the kernels must keep listed, pinned independently of the header so that
# removing any of them from DM_PAIRS / DM_MIX fails the offline test (test_qwen4exp_dm_pairs.py). It holds the pairs
# of the converter's own paths (NVFP4 40, MXFP8 46; the checkpoint experts) and of the Qwen4 GGUF packs in the wild:
# UD-IQ3_XXS and GSQ-RCO mixes (IQ2/IQ3/IQ4/IQ1), K-quants and Q8_0, IQ4_NL, Q5_0/Q5_1, Q2_0/Q2_K/Q3_K mixes.
CONVERTER_PAIRS = frozenset({
    # IQ2/IQ3/IQ4/IQ1 mixes of Qwen4-35B-A3B GGUFs (ISTA-DASLab GSQ-RCO, UD-IQ3_XXS)
    (21, 21), (22, 21), (16, 21), (17, 21), (18, 21), (22, 22), (17, 22), (21, 22), (22, 18), (17, 18), (18, 18),
    (29, 16), (16, 17),
    (16, 22), (17, 17), (21, 17), (29, 17), (29, 22), (21, 18), (19, 16), (19, 22),
    # down IQ4_NL / Q2_0 / Q5_0 / Q5_1 / Q4_K / Q5_K / Q6_K / Q8_0
    (16, 20), (17, 20), (18, 20), (21, 20), (22, 20), (23, 20), (29, 20), (42, 20),
    (16, 42), (17, 42), (18, 42), (21, 42), (22, 42), (23, 42), (29, 42), (42, 42),
    (16, 6), (17, 6), (18, 6), (21, 6), (22, 6), (23, 6), (29, 6), (42, 6),
    (22, 7), (18, 7), (21, 7),
    # NVFP4 / MXFP8 checkpoint experts, K-quant and IQ4_XS mixes
    (40, 40), (46, 46), (12, 7), (12, 8), (13, 8), (14, 8), (8, 8), (21, 8), (23, 8),
    (20, 12), (21, 12), (22, 12), (20, 13), (21, 13), (22, 13), (23, 13),
    (12, 14), (13, 14), (14, 14),
    (12, 13), (8, 13), (13, 13),
    (23, 12), (12, 12), (14, 12), (13, 12),
    (10, 23), (11, 23), (12, 23), (23, 23), (11, 12),
    (29, 21), (18, 23), (21, 23),
})

# Mixed gate/up layers: (gate, up, down). The installed Qwen4 pack carries (18, 23, 18), (18, 23, 23) and (23, 12, 13).
CONVERTER_MIX = frozenset({
    (22, 16, 42), (13, 12, 12), (12, 13, 12), (13, 12, 13), (12, 13, 13),
    (18, 23, 18), (18, 23, 23), (23, 12, 13),
})

TAIL_OFF_NOTE = "the device-planned MoE tail will be off for this pack"


@dataclass(frozen=True)
class Gate:
    """The device-planned MoE tail's expert format lists, parsed from dec_moe_experts.cuh."""
    gu_formats: frozenset[int]                  # DM_GU_FMTS
    d_formats: frozenset[int]                   # DM_D_FMTS
    pairs: frozenset[tuple[int, int]]           # DM_PAIRS: (gate/up type, down type)
    mix_gu_formats: frozenset[tuple[int, int]]  # DM_MIX_GU_FMTS: (gate type, up type), gate != up
    mix: frozenset[tuple[int, int, int]]        # DM_MIX: (gate type, up type, down type), gate != up

    def covers(self, gate: int, up: int, down: int) -> bool:
        """Whether a layer's (gate, up, down) expert types are a combination the kernels are built for."""
        if gate == up:
            return (gate, down) in self.pairs
        return (gate, up, down) in self.mix


def _macro_body(text: str, name: str) -> str:
    """The replacement text of `#define name(X) ...`, with backslash line continuations joined."""
    lines = text.splitlines()
    head = re.compile(r"\s*#\s*define\s+" + re.escape(name) + r"\(X\)\s*(.*)")
    for i, line in enumerate(lines):
        m = head.match(line)
        if m is None:
            continue
        parts = [m.group(1)]
        while parts[-1].rstrip().endswith("\\"):
            parts[-1] = parts[-1].rstrip()[:-1]
            i += 1
            if i >= len(lines):
                raise ValueError(f"{name}: macro continuation runs past the end of the file")
            parts.append(lines[i])
        return " ".join(parts)
    raise ValueError(f"{name}: macro not found")


def _macro_items(text: str, name: str) -> list[tuple[int, ...]]:
    rows = []
    for args in re.findall(r"X\(([^()]*)\)", _macro_body(text, name)):
        fields = [a.strip() for a in args.split(",") if a.strip()]
        rows.append(tuple(int(a, 0) for a in fields))
    if not rows:
        raise ValueError(f"{name}: macro has no X(...) entries")
    return rows


def parse_text(text: str) -> Gate:
    """Parse the five DM_* macros from the header's source text."""
    for name, arity in (("DM_GU_FMTS", 1), ("DM_D_FMTS", 1), ("DM_PAIRS", 2), ("DM_MIX_GU_FMTS", 2), ("DM_MIX", 3)):
        bad = [r for r in _macro_items(text, name) if len(r) != arity]
        if bad:
            raise ValueError(f"{name}: X(...) takes {arity} types, got {bad[:3]}")
    gu = _macro_items(text, "DM_GU_FMTS")
    down = _macro_items(text, "DM_D_FMTS")
    return Gate(
        gu_formats=frozenset(r[0] for r in gu),
        d_formats=frozenset(r[0] for r in down),
        pairs=frozenset(_macro_items(text, "DM_PAIRS")),
        mix_gu_formats=frozenset(_macro_items(text, "DM_MIX_GU_FMTS")),
        mix=frozenset(_macro_items(text, "DM_MIX")),
    )


def parse_gate(path: Path | str = HEADER) -> Gate:
    return parse_text(Path(path).read_text(encoding="utf-8"))


def missing_pairs(gate: Gate | None = None) -> set[tuple[int, int]]:
    """Converter-allowed uniform pairs the kernels' DM_PAIRS lacks (empty on a healthy header)."""
    gate = parse_gate() if gate is None else gate
    return set(CONVERTER_PAIRS) - set(gate.pairs)


def missing_mix(gate: Gate | None = None) -> set[tuple[int, int, int]]:
    """Converter-allowed mixed gate/up triples the kernels' DM_MIX lacks."""
    gate = parse_gate() if gate is None else gate
    return set(CONVERTER_MIX) - set(gate.mix)


def uncovered(layout, gate: Gate | None = None) -> list[tuple[int, int, int, int]]:
    """(layer, gate type, up type, down type) rows of an `experts.layout` the tail does not cover.

    `layout` rows are `model_sections.Experts.layout` tuples `(layer, gate_type, down_type, offset, blob, names,
    up_type)`; shorter checkpoint rows without up_type have up_type == gate_type."""
    gate = parse_gate() if gate is None else gate
    bad = []
    for row in layout:
        layer, g, d = int(row[0]), int(row[1]), int(row[2])
        up = int(row[6]) if len(row) > 6 else g
        if not gate.covers(g, up, d):
            bad.append((layer, g, up, d))
    return bad


def _format(t: int) -> str:
    name = GGML_TYPES.get(t)
    return f"{t} {name}" if name else str(t)


def _layers(layers: list[int]) -> str:
    runs: list[list[int]] = []
    for l in sorted(layers):
        if runs and l == runs[-1][1] + 1:
            runs[-1][1] = l
        else:
            runs.append([l, l])
    joined = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs)
    return f"{'layer' if len(layers) == 1 else 'layers'} {joined}"


def warnings(layout, gate: Gate | None = None) -> list[str]:
    """One warning line per converter-emitted expert combination not in DM_PAIRS / DM_MIX (empty when covered)."""
    gate = parse_gate() if gate is None else gate
    by: dict[tuple[int, int, int], list[int]] = {}
    for layer, g, up, d in uncovered(layout, gate):
        by.setdefault((g, up, d), []).append(layer)
    out = []
    for (g, up, d), layers in sorted(by.items()):
        where = _layers(layers)
        if g == up:
            combo = (f"gate/up {_format(g)} with down {_format(d)} (pair ({g}, {d})) on {where} is not in DM_PAIRS")
        else:
            combo = (f"gate {_format(g)} with up {_format(up)} and down {_format(d)} "
                     f"(mix ({g}, {up}, {d})) on {where} is not in DM_MIX")
        out.append(f"WARNING: qwen4exp experts: {combo}; {TAIL_OFF_NOTE}")
    return out


def warn_uncovered(layout, gate: Gate | None = None, file=None) -> list[str]:
    """Print a non-fatal WARNING for each uncovered expert format combination; returns the lines printed. The pack
    is still written: the engine keeps the device-planned MoE tail off and warns at load/decode."""
    lines = warnings(layout, gate)
    stream = sys.stderr if file is None else file
    for line in lines:
        print(line, file=stream, flush=True)
    return lines
