"""--lastkv DIR --into PACK.basalt: attach LastKV adapter weights (prepared dir) as the `lastkv` section.

DIR is the output of D:/xsw-labs/lastkv/prep_lastkv_weights.py: meta.json plus layer_<il>.safetensors (F32 tensors for
each consumer QSA layer).  The section stores every tensor raw F32 little-endian at 256-byte boundaries; meta.lastkv
records the LastKV settings (donor_layer, chunk_size, sink_tokens, prev_chunk_mode, rotary_dim, dyn_rank, ...) and each
layer's tensor offsets.  Only qwen4exp packs whose QSA layers (layer % full_attention_interval == interval - 1) equal
the consumer layers plus the donor layer are accepted.  No other section moves; --undo-dir allows the converter's
roll-back.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # model_file lives in tools/

SECTION = "lastkv"


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


@contextlib.contextmanager
def staged_file(folder: Path, prefix: str):
    f = tempfile.NamedTemporaryFile(dir=folder, prefix=prefix, suffix=".bin", delete=False)
    try:
        yield f
    finally:
        f.close()
        Path(f.name).unlink(missing_ok=True)


def add_lastkv(args) -> None:
    from model_file import ModelFile, append_section

    pack = Path(args.into)
    d = Path(args.lastkv)
    if not pack.is_file():
        die(f"missing input: {pack}")
    meta_p = d / "meta.json"
    if not meta_p.is_file():
        die(f"{d}: expected meta.json and layer_<il>.safetensors")
    lmeta = json.loads(meta_p.read_text(encoding="utf-8"))
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack} is not a qwen4exp pack")
    if SECTION in m.names() or meta.get("lastkv"):
        die(f"{pack} has a lastkv section already")
    interval = int(kv.get("qwen4exp.full_attention_interval", 0))
    nlayers = int(kv.get("qwen4exp.block_count", 0))
    qsa = [l for l in range(nlayers) if interval and l % interval == interval - 1]
    consumers = [int(x) for x in lmeta["consumer_layers"]]
    donor = int(lmeta["donor_layer"])
    if qsa != sorted(consumers + [donor]):
        die(f"pack QSA layers {qsa} != lastkv consumers+donor {sorted(consumers + [donor])}")
    rec = {"section": SECTION, "format": "tensors", "meta": lmeta, "layers": {}}
    with staged_file(pack.parent, ".lastkv-") as tmp:
        at = 0
        for il in consumers:
            fp = d / f"layer_{il:02d}.safetensors"
            if not fp.is_file():
                die(f"missing {fp}")
            tensors = load_file(str(fp))
            layer = {}
            for name, arr in sorted(tensors.items()):
                arr = np.ascontiguousarray(arr, dtype="<f4")
                pad = -at % 256
                tmp.write(b"\0" * pad)
                at += pad
                layer[name] = {"shape": list(arr.shape), "offset": at, "bytes": int(arr.nbytes), "type": "F32"}
                tmp.write(arr.tobytes())
                at += int(arr.nbytes)
            rec["layers"][str(il)] = layer
        rec["bytes"] = at
        tmp.close()
        meta["lastkv"] = rec
        try:
            append_section(str(pack), SECTION, tmp.name,
                           json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), args.undo_dir)
        except (ValueError, FileExistsError) as e:
            die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--into", required=True, help="PACK.basalt to attach the lastkv section to")
    ap.add_argument("--lastkv", required=True, help="prepared dir (meta.json + layer_XX.safetensors)")
    ap.add_argument("--undo-dir", default=None)
    add_lastkv(ap.parse_args())


if __name__ == "__main__":
    main()
