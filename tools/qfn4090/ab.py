#!/usr/bin/env python3
"""Compare two Basalt-4090 builds on the same Flash-Next pack: speed, memory and answer quality.

  python tools/qfn4090/ab.py speed   --root C:\\AI\\basalt-4090 --model PACK --out new.json [-r 3] [-- ENGINE FLAGS]
  python tools/qfn4090/ab.py score   --root C:\\AI\\basalt-4090-old --model PACK --streams streams.json --out old [-- ENGINE FLAGS]
  python tools/qfn4090/ab.py compare old new                    KLD, top-1 agreement and loss, position by position
  python tools/qfn4090/ab.py table old.json new.json            the before/after speed table

`speed` runs basalt-bench (greedy fixtures, prefill at three depths, seeded so both builds read the same tokens) and
samples VRAM and RAM. `score` teacher-forces fixed token streams: each stream's first part is read by the prompt path, the
rest is scored by the decode path. The streams are made once, by the build that runs `score` first (use the old one), from
the bench prompts and the model's own greedy replies, plus ordinary text at a long prompt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

DEPTHS = "1024,4096,16384,65536"
ENGINE = ["--kv", "int8", "--resident-experts", "--vram-reserve-mib", "700"]


def env():
    e = dict(os.environ)
    base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    for v in sorted(base.glob("v13*"), reverse=True)[:1]:
        e["PATH"] = f"{v}\\bin;{v}\\bin\\x64;" + e["PATH"]
    return e


class Memory(threading.Thread):
    """Peak VRAM in use and lowest free RAM while a run lasts."""
    def __init__(self):
        super().__init__(daemon=True)
        self.vram, self.ram_free, self.stop = 0, 1 << 62, threading.Event()

    def run(self):
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f, ctypes.c_ulonglong) for f in "abcdefg"]
        while not self.stop.wait(0.5):
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout
                self.vram = max(self.vram, int(q.split()[0]))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            m = M()
            m.n = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            self.ram_free = min(self.ram_free, m.b)


def speed(a, extra):
    root = Path(a.root)
    cmd = [str(root / "bin" / "basalt-bench.exe"), "--model", a.model, "--fixtures", str(root / "data" / "bench"),
           "-r", str(a.r), "--seed", "1", "-o", "json"]
    if a.tests:
        cmd += ["-t", a.tests]
    if a.depths:
        cmd += ["-p", a.depths]
    cmd += [*ENGINE, "--max-context", "262144", *extra]
    mem = Memory()
    mem.start()
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), cwd=root)
    mem.stop.set()
    out = {"cmd": cmd, "seconds": round(time.time() - t, 1), "code": r.returncode, "vram_peak_mib": mem.vram,
           "ram_free_min_gib": round(mem.ram_free / 2**30, 1), "stdout": r.stdout, "stderr": r.stderr[-6000:]}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(r.stdout if r.returncode == 0 else r.stdout + r.stderr[-3000:])
    print(f"peak VRAM {mem.vram} MiB, least free RAM {out['ram_free_min_gib']} GiB, {out['seconds']} s")
    return r.returncode


class Engine:
    def __init__(self, root, model, flags, log):
        self.p = subprocess.Popen([str(Path(root) / "bin" / "basalt.exe"), "--serve", "--model", model, *flags],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True,
                                  encoding="utf-8", errors="replace", bufsize=1, env=env(), cwd=root)
        for line in self.p.stdout:
            if line.startswith("READY"):
                return
        raise SystemExit(f"the engine did not start: see {log}")

    def ask(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        toks = []
        for got in self.p.stdout:
            if got.startswith("T "):
                toks.append(int(got.split()[1]))
            elif got.startswith("DONE"):
                return toks
            elif got.startswith("ERR"):
                raise SystemExit(got)
        raise SystemExit("the engine ended")

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(60)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()


def ids_of(path):
    return [[int(t) for t in l.split(",") if t.strip()] for l in Path(path).read_text().splitlines() if l.strip()]


def score(a, extra):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = (out / "rows.tsv").resolve()
    rows.unlink(missing_ok=True)
    flags = [*ENGINE, "--max-context", "32768", "--adapt-swaps", "0", "--ppl-out", str(rows), *extra]
    e = Engine(a.root, a.model, flags, out / "engine.log")
    sf = Path(a.streams)
    if not sf.exists():
        d = Path(a.root) / "data" / "bench"
        streams = []
        for n in ("conv", "prose", "struct"):
            p = ids_of(d / f"{n}.ids")[0]
            streams.append({"name": n, "from": len(p), "ids": p + e.ask(f"GEN 1000 temperature=0 {','.join(map(str, p))}")})
        text = [t for part in ids_of(d / "prefill.ids") for t in part]
        text = (text * (17000 // len(text) + 1))[:17000] if len(text) < 17000 else text
        # ordinary text after a prompt under and over the size from which every expert is streamed
        streams.append({"name": "text after 2K", "from": 2000, "ids": text[:3500]})
        streams.append({"name": "text after 8K", "from": 8000, "ids": text[:9500]})
        sf.write_text(json.dumps(streams))
    streams = json.loads(sf.read_text())
    for s in streams:
        start = rows.stat().st_size if rows.exists() else 0
        e.ask(f"GEN 1 temperature=0 score={s['from']} score_top=256 {','.join(map(str, s['ids']))}")
        with open(rows, encoding="utf-8") as f:
            f.seek(start)
            (out / f"{s['name'].replace(' ', '_')}.tsv").write_text(f.read(), encoding="utf-8")
        print("scored", s["name"], len(s["ids"]) - s["from"])
    e.close()
    return 0


def read_rows(p):
    got = {}
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) < 4:
            continue
        top = {}
        for x in " ".join(f[4:]).split():
            i, _, v = x.partition(":")
            top[int(i)] = float(v)
        got[int(f[0])] = (float(f[2]), top)
    return got


def compare(a):
    print(f"{'stream':<16}{'rows':>6}{'KLD':>11}{'top-1':>9}{'loss before':>13}{'after':>9}{'difference':>20}")
    for p in sorted(Path(a.a).glob("*.tsv")):
        if p.name == "rows.tsv":
            continue
        x, y = read_rows(p), read_rows(Path(a.b) / p.name)
        ks = sorted(set(x) & set(y))
        kl, same, d = [], 0, []
        for k in ks:
            (n0, t0), (n1, t1) = x[k], y[k]
            common = set(t0) & set(t1)
            s = r0 = r1 = 0.0
            for i in common:
                q0, q1 = math.exp(t0[i]), math.exp(t1[i])
                s += q0 * (t0[i] - t1[i])
                r0 += q0
                r1 += q1
            r0, r1 = max(1 - r0, 1e-9), max(1 - r1, 1e-9)   # everything else is one bucket
            kl.append(s + r0 * math.log(r0 / r1))
            same += max(t0, key=t0.get) == max(t1, key=t1.get)
            d.append(n1 - n0)
        if not ks:
            print(f"{p.stem:<16} no common rows")
            continue
        se = statistics.pstdev(d) / math.sqrt(len(d))
        print(f"{p.stem:<16}{len(ks):>6}{statistics.fmean(kl):>11.6f}{same / len(ks):>9.2%}{statistics.fmean(x[k][0] for k in ks):>13.4f}"
              f"{statistics.fmean(y[k][0] for k in ks):>9.4f}{statistics.fmean(d):>+12.4f} ± {se:.4f}")
    return 0


def table(a):
    for p in (a.a, a.b):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        print(f"== {p}: VRAM {d['vram_peak_mib']} MiB, least free RAM {d['ram_free_min_gib']} GiB\n{d['stdout']}")
    return 0


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("speed", "score"):
        q = sp.add_parser(n)
        q.add_argument("--root", required=True)
        q.add_argument("--model", required=True)
        q.add_argument("--out", required=True)
        if n == "speed":
            q.add_argument("-r", type=int, default=3)
            q.add_argument("--tests", default="conv,struct,prose")
            q.add_argument("--depths", default=DEPTHS)
        else:
            q.add_argument("--streams", required=True)
    for n in ("compare", "table"):
        q = sp.add_parser(n)
        q.add_argument("a")
        q.add_argument("b")
    a = ap.parse_args(argv)
    return {"speed": lambda: speed(a, extra), "score": lambda: score(a, extra), "compare": lambda: compare(a),
            "table": lambda: table(a)}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
