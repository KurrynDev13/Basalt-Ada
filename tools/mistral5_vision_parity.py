"""The engine's image-encoder rows against the torch reference's (tools/mistral5_reference.py, float32 on the CPU).

    build/mistral5_vision_parity PACK OUT IMAGE...        # writes OUT/imgN.planar.npy (the encoder's input) and imgN.rows.npy
    python tools/mistral5_vision_parity.py --pack PACK --dir OUT
    python tools/mistral5_vision_parity.py --pair DIR_BF16 DIR_Q8_0

The reference's rows are saved beside them as imgN.ref.npy. For each picture: the rows' cosine to the reference's, the
smallest and the mean over rows, and the relative L2 error. `--ref-pack PACK` builds the reference's weights from that pack
instead of `--pack`: a Q8_0 tower scored against a reference made of the BF16 pack's weights is compared with the BF16
tower, not with itself. `--pair A B` reads two runs' imgN.rows.npy (the engine's rows of the two packs on the same
pictures) and prints their difference: the largest absolute difference, the relative L2 error and the mean cosine between
them; it needs numpy only.
Exits 1 when a picture's mean cosine is below --min-cos or its relative L2 error above --max-rel. The engine keeps the tower's
activations in BF16 with FP32 accumulation, so single rows whose reference norm is small can sit well below the mean; the
same tower run in BF16 in torch is about twice as far from the FP32 reference as the engine is."""
from __future__ import annotations

import argparse
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:                          # --pair only compares two runs' rows; torch and the reference are for scoring one
    import torch
    import mistral5_reference as R
except ImportError:
    torch = R = None


def q8_0_dequant(raw: np.ndarray, rows: int, cols: int):
    """A Q8_0 tower matrix (ggml blocks of 32: an fp16 scale, then 32 int8 codes) as float32."""
    b = torch.from_numpy(raw.reshape(rows, cols // 32, 34).copy())
    d = b[:, :, :2].view(torch.float16).squeeze(-1).to(torch.float32)
    q = b[:, :, 2:].view(torch.int8).to(torch.float32)
    return (q * d[..., None]).reshape(rows, cols)


def tower_weights(pack):
    """PackWeights that also reads the vision tower's Q8_0 matrices (a pack made after the tower was quantized)."""
    class TowerWeights(R.PackWeights):
        def get(self, name):
            t = self.tens.get(name)
            if t is None or t["type"] != "Q8_0":
                return super().get(name)
            shape = list(reversed(t["shape"]))
            raw = np.asarray(self.gmap[self.goff + t["offset"]:self.goff + t["offset"] + t["bytes"]])
            return q8_0_dequant(raw, shape[0], int(np.prod(shape[1:])))
    return TowerWeights(pack)


def rows_files(d: str) -> list[str]:
    return sorted(glob.glob(d + "/img*.rows.npy"), key=lambda p: int(pathlib.Path(p).name[3:].split(".")[0]))


def pair(dir_a: str, dir_b: str) -> int:
    """Two runs of the encoder on the same pictures: how far the two packs' rows are from each other."""
    a_files, b_files = rows_files(dir_a), rows_files(dir_b)
    if [pathlib.Path(f).name for f in a_files] != [pathlib.Path(f).name for f in b_files] or not a_files:
        print(f"FAIL: {dir_a} and {dir_b} hold different pictures")
        return 1
    bad = 0
    for fa, fb in zip(a_files, b_files):
        x, y = np.load(fa), np.load(fb)
        if x.shape != y.shape:
            print(f"FAIL {pathlib.Path(fa).name}: shape {x.shape} against {y.shape}")
            bad += 1
            continue
        diff = x - y
        rel = np.linalg.norm(diff) / np.linalg.norm(y)
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        print(f"{pathlib.Path(fa).name}: {x.shape[0]} rows, max abs {np.abs(diff).max():.6g}, rel L2 {rel:.6f}, "
              f"cos min {cos.min():.6f} mean {cos.mean():.6f}", flush=True)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", help="the pack whose engine rows are scored")
    ap.add_argument("--dir", help="the directory of that pack's imgN.planar.npy and imgN.rows.npy")
    ap.add_argument("--ref-pack", help="build the reference's weights from this pack instead of --pack")
    ap.add_argument("--pair", nargs=2, metavar="DIR", help="two runs' row directories: print how far the two packs are")
    ap.add_argument("--min-cos", type=float, default=0.995)
    ap.add_argument("--max-rel", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.pair:
        sys.exit(pair(*a.pair))
    if not a.pack or not a.dir:
        ap.error("--pack and --dir are required (or --pair DIR DIR)")
    if torch is None or R is None:
        ap.error("torch is needed to build the reference; --pair only compares two runs' rows")
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    ref = R.Reference(tower_weights(a.ref_pack or a.pack), fp8_kv=True)
    bad = 0
    for f in sorted(glob.glob(a.dir + "/img*.planar.npy"), key=lambda p: int(pathlib.Path(p).name[3:].split(".")[0])):
        mine = np.load(f.replace(".planar.", ".rows."))
        want = ref.vision(torch.from_numpy(np.load(f)).float()).numpy()
        np.save(f.replace(".planar.", ".ref."), want)
        if mine.shape != want.shape:
            print(f"FAIL {f}: shape {mine.shape} against {want.shape}")
            bad += 1
            continue
        cos = (mine * want).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(want, axis=1))
        rel = np.linalg.norm(mine - want) / np.linalg.norm(want)
        ok = cos.mean() >= a.min_cos and rel <= a.max_rel
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {pathlib.Path(f).name}: {mine.shape[0]} rows, cos min {cos.min():.6f} mean {cos.mean():.6f}, rel L2 {rel:.5f}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
