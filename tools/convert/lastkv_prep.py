"""Prepare LastKV adapter weights for a qwen4exp .basalt pack.

Input : the released LastKV adapter file (e.g. lastkv_alphas.safetensors of the
        LastKV-Qwen4-Preview weights, tensor names blend_params.<name>, consumer axis first) and the
        model config.json holding lastkv_consumer_to_donor and the lastkv_* settings.
Output: DIR/meta.json, DIR/layer_<il>.safetensors (F32 tensors per consumer layer) and
        DIR/manifest.json (shapes and sha256 prefixes); DIR is then passed to
        `python tools/convert/lastkv_attach.py --into PACK.basalt --lastkv DIR`.

Qwen4-35B-A3B geometry: 40 layers, full_attention_interval 4, n_head 16, n_kv 2, head_dim 256,
rotary_dim 64 (partial 0.25), hidden 2048, dyn_rank 128 (xhdual: hi/lo = the two donor KV heads).
"""
import argparse
import hashlib
import json
import os

import numpy as np
from safetensors.numpy import load_file, save_file

CONSUMERS = [3, 7, 11, 15, 19, 23, 31, 35, 39]
DONOR = 27
EXPECTED_SHAPES = {
    "alpha_idx_logits": (1,),
    "alpha_k_logits": (2,),
    "alpha_v_logits": (2,),
    "dyno_w1": (16, 512, 128),
    "dyno_w2": (16, 128, 256),
    "dyno_wq": (16, 192, 128),
    "dynq_w1": (16, 192, 128),
    "dynq_w2": (16, 128, 384),
    "dynq_w3": (16, 192, 128),
    "mk_nope_hi": (384, 384),
    "mk_nope_lo": (384, 384),
    "mk_rope_a_hi": (2, 2, 32),
    "mk_rope_a_lo": (2, 2, 32),
    "mk_rope_b_hi": (2, 2, 32),
    "mk_rope_b_lo": (2, 2, 32),
    "mv_hi": (512, 512),
    "mv_lo": (512, 512),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alphas", required=True, help="lastkv_alphas.safetensors")
    ap.add_argument("--config", required=True, help="model config.json with lastkv_consumer_to_donor")
    ap.add_argument("--out", required=True, help="output directory for lastkv_attach.py")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    c2d = cfg.get("lastkv_consumer_to_donor") or (cfg.get("text_config", {}).get("lastkv_consumer_to_donor"))
    assert c2d, "no lastkv_consumer_to_donor in config"
    cons = sorted(int(k) for k in c2d)
    assert cons == CONSUMERS, (cons, CONSUMERS)
    assert all(int(v) == DONOR for v in c2d.values())
    tensors = load_file(args.alphas)
    stacked = {}
    for k, v in tensors.items():
        if not k.startswith("blend_params."):
            raise SystemExit("unexpected tensor name: " + k)
        name = k.split(".", 1)[1]
        if name not in EXPECTED_SHAPES:
            raise SystemExit("unexpected adapter tensor: " + name)
        if v.shape[1:] != EXPECTED_SHAPES[name]:
            raise SystemExit(f"{name}: shape {v.shape[1:]} != {EXPECTED_SHAPES[name]}")
        if v.shape[0] != len(CONSUMERS):
            raise SystemExit(f"{name}: first dim {v.shape[0]} != {len(CONSUMERS)}")
        stacked[name] = v

    os.makedirs(args.out, exist_ok=True)
    manifest = {}
    for i, il in enumerate(CONSUMERS):
        layer = {name: np.ascontiguousarray(stacked[name][i]) for name in stacked}
        path = os.path.join(args.out, f"layer_{il:02d}.safetensors")
        save_file(layer, path)
        manifest[str(il)] = {
            name: {"shape": list(t.shape), "dtype": str(t.dtype),
                   "sha256": hashlib.sha256(t.tobytes()).hexdigest()[:16]}
            for name, t in layer.items()
        }
    meta = {
        "donor_layer": DONOR,
        "consumer_layers": CONSUMERS,
        "consumer_to_donor": {str(k): DONOR for k in CONSUMERS},
        "chunk_size": int(cfg.get("lastkv_chunk_size", 2048)),
        "sink_tokens": int(cfg.get("lastkv_sink_tokens", 1024)),
        "prev_chunk_mode": cfg.get("lastkv_prev_chunk_mode", "sliding_1c"),
        "rotary_dim": 64,
        "head_dim": 256,
        "n_head": 16,
        "n_kv": 2,
        "dyn_rank": int(cfg.get("lastkv_dyn_rank", 128)),
        "use_cross_head_dual_donor": bool(cfg.get("lastkv_use_cross_head_dual_donor", True)),
        "use_dyn_adapter": bool(cfg.get("lastkv_use_dyn_adapter", True)),
        "use_kv_adapter": bool(cfg.get("lastkv_use_kv_adapter", True)),
        "keep_own_indexer": bool(cfg.get("lastkv_keep_own_indexer", True)),
        "note": "adapter alphas fitted to the weights they were trained on; validate quality on the target pack",
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"), indent=1)
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"), indent=1)
    print("wrote", args.out, "layers", len(manifest), "tensors/layer", len(manifest[str(CONSUMERS[0])]))


if __name__ == "__main__":
    main()
