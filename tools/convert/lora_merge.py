"""Merge a PEFT LoRA adapter into Qwen4 GGUF projection tensors during conversion.

The engine's decode path requires native quantized weights for the QSA q/o and
GDN out projections, so the merged tensors are stored as Q8_0 rows.  This is a
conversion-time merge, not a runtime LoRA: the pack is self-contained after it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import model_sections as S

_MODULE_SUFFIX = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "linear_attn.out_proj": "ssm_out.weight",
}
_KEY_RE = re.compile(r"^layers\.(\d+)\.(self_attn\.[qkvo]_proj|linear_attn\.out_proj)\.lora_([AB])\.weight$")


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n).decode("utf-8"))
        data = f.read()
    out = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype, shape, (lo, hi) = meta["dtype"], meta["shape"], meta["data_offsets"]
        raw = data[lo:hi]
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32)
        elif dtype == "F64":
            arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
        else:
            raise S.ConvertError(f"{path}: unsupported adapter dtype {dtype} for {key}")
        out[key] = arr.reshape(shape)
    return out


class LoraAdapter:
    """The Qwen4 PEFT adapter pairs mapped to their GGUF tensor names."""

    def __init__(self, path, model_names=None):
        p = Path(path)
        if p.is_dir():
            sf, cfgp = p / "adapter_model.safetensors", p / "adapter_config.json"
        else:
            sf, cfgp = p, p.with_name("adapter_config.json")
        if not sf.is_file():
            raise S.ConvertError(f"missing LoRA weights: {sf}")
        if not cfgp.is_file():
            raise S.ConvertError(f"missing LoRA config: {cfgp}")
        try:
            cfg = json.loads(cfgp.read_text(encoding="utf-8"))
            self.r = int(cfg["r"])
            self.alpha = float(cfg.get("lora_alpha", self.r))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            raise S.ConvertError(f"{cfgp}: invalid LoRA config ({e})") from None
        if self.r <= 0:
            raise S.ConvertError(f"{cfgp}: LoRA rank must be positive")
        self.factor = self.alpha / self.r
        self.sf = sf
        arrays = _read_safetensors(sf)
        pairs: dict[str, dict[str, np.ndarray]] = {}
        for key, arr in arrays.items():
            name = key
            while name.startswith("base_model.model."):
                name = name[len("base_model.model."):]
            if name.startswith("model."):
                name = name[len("model."):]
            m = _KEY_RE.match(name)
            if not m:
                raise S.ConvertError(f"{sf}: unsupported Qwen4 adapter tensor {key}")
            layer, module, ab = int(m.group(1)), m.group(2), m.group(3)
            target = f"blk.{layer}.{_MODULE_SUFFIX[module]}"
            pairs.setdefault(target, {})[ab] = arr
        if not pairs:
            raise S.ConvertError(f"{sf}: holds no supported Qwen4 LoRA tensors")
        self.targets = {}
        for target, pair in pairs.items():
            if "A" not in pair or "B" not in pair:
                raise S.ConvertError(f"{sf}: {target} has only one of lora_A/lora_B")
            a, b = pair["A"], pair["B"]
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != self.r or b.shape[1] != self.r:
                raise S.ConvertError(f"{sf}: {target} shapes {tuple(a.shape)}/{tuple(b.shape)} do not match rank {self.r}")
            if model_names is not None and target not in model_names:
                raise S.ConvertError(f"{sf}: target {target} is absent from this model")
            self.targets[target] = (a, b)

    def apply(self, name: str, raw: np.ndarray, type_name: str, shape, store: str = "Q8_0") -> bytes | None:
        """The merged bytes for a target tensor (Q8_0 or BF16); None when the adapter does not touch it."""
        pair = self.targets.get(name)
        if pair is None:
            return None
        if len(shape) != 2:
            raise S.ConvertError(f"{name}: adapter targets a 2-D projection, got shape {list(shape)}")
        a, b = pair
        out_dim, in_dim = int(shape[1]), int(shape[0])
        delta = (b @ a) * self.factor
        if delta.shape != (out_dim, in_dim):
            raise S.ConvertError(
                f"{name}: adapter delta {tuple(delta.shape)} does not match GGUF projection [{in_dim}, {out_dim}]")
        values = S._dequantize(raw, type_name)
        if values.size != out_dim * in_dim:
            raise S.ConvertError(f"{name}: source has {values.size} values, expected {out_dim * in_dim}")
        merged = values.reshape(out_dim, in_dim) + delta
        if not np.isfinite(merged).all():
            raise S.ConvertError(f"{name}: merged weights contain non-finite values")
        if store == "BF16":
            return S.bf16_bytes(np.ascontiguousarray(merged, dtype="<f4").view(np.uint8), "F32")
        if store != "Q8_0":
            raise S.ConvertError(f"{name}: unsupported LoRA merge storage {store}")
        if merged.size % 32:
            raise S.ConvertError(f"{name}: Q8_0 rows need a multiple of 32 values")
        return S.q8_0(merged.reshape(-1))


class LoraStack:
    """Several PEFT adapters merged into the same tensors: deltas are summed."""

    def __init__(self, adapters):
        self.adapters = list(adapters)
        self.targets = {}
        for ad in self.adapters:
            for name in ad.targets:
                self.targets.setdefault(name, []).append(ad)
        self.r = self.adapters[0].r
        self.alpha = self.adapters[0].alpha

    def apply(self, name: str, raw: np.ndarray, type_name: str, shape, store: str = "Q8_0") -> bytes | None:
        ads = self.targets.get(name)
        if not ads:
            return None
        if len(shape) != 2:
            raise S.ConvertError(f"{name}: adapter targets a 2-D projection, got shape {list(shape)}")
        out_dim, in_dim = int(shape[1]), int(shape[0])
        delta = None
        for ad in ads:
            a, b = ad.targets[name]
            d = (b @ a) * ad.factor
            if d.shape != (out_dim, in_dim):
                raise S.ConvertError(
                    f"{name}: adapter delta {tuple(d.shape)} does not match GGUF projection [{in_dim}, {out_dim}]")
            delta = d if delta is None else delta + d
        values = S._dequantize(raw, type_name)
        if values.size != out_dim * in_dim:
            raise S.ConvertError(f"{name}: source has {values.size} values, expected {out_dim * in_dim}")
        merged = values.reshape(out_dim, in_dim) + delta
        if not np.isfinite(merged).all():
            raise S.ConvertError(f"{name}: merged weights contain non-finite values")
        if store == "BF16":
            return S.bf16_bytes(np.ascontiguousarray(merged, dtype="<f4").view(np.uint8), "F32")
        if store != "Q8_0":
            raise S.ConvertError(f"{name}: unsupported LoRA merge storage {store}")
        if merged.size % 32:
            raise S.ConvertError(f"{name}: Q8_0 rows need a multiple of 32 values")
        return S.q8_0(merged.reshape(-1))
