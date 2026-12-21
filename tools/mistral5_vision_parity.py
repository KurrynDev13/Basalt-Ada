"""The engine's image-encoder rows against the torch reference's (tools/mistral5_reference.py, float32 on the CPU).

    build/mistral5_vision_parity PACK OUT IMAGE...        # writes OUT/imgN.planar.npy (the encoder's input) and imgN.rows.npy
    python tools/mistral5_vision_parity.py --pack PACK --dir OUT

The reference's rows are saved beside them as imgN.ref.npy. For each picture: the rows' cosine to the reference's, the smallest and the mean over rows, and the relative L2 error.
Exits 1 when a picture's mean cosine is below --min-cos or its relative L2 error above --max-rel. The engine keeps the tower's
activations in BF16 with FP32 accumulation, so single rows whose reference norm is small can sit well below the mean; the
same tower run in BF16 in torch is about twice as far from the FP32 reference as the engine is."""
import argparse
import glob
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mistral5_reference as R  # noqa: E402


def q8_0_dequant(raw: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    """A Q8_0 tower matrix (ggml blocks of 32: an fp16 scale, then 32 int8 codes) as float32."""
    b = torch.from_numpy(raw.reshape(rows, cols // 32, 34).copy())
    d = b[:, :, :2].view(torch.float16).squeeze(-1).to(torch.float32)
    q = b[:, :, 2:].view(torch.int8).to(torch.float32)
    return (q * d[..., None]).reshape(rows, cols)


class TowerWeights(R.PackWeights):
    """PackWeights that also reads the vision tower's Q8_0 matrices (a pack made after the tower was quantized)."""

    def get(self, name: str) -> torch.Tensor:
        t = self.tens.get(name)
        if t is None or t["type"] != "Q8_0":
            return super().get(name)
        shape = list(reversed(t["shape"]))
        raw = np.asarray(self.gmap[self.goff + t["offset"]:self.goff + t["offset"] + t["bytes"]])
        return q8_0_dequant(raw, shape[0], int(np.prod(shape[1:])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--min-cos", type=float, default=0.995)
    ap.add_argument("--max-rel", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    ref = R.Reference(TowerWeights(a.pack), fp8_kv=True)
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
