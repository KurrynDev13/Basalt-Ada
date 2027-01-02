#!/usr/bin/env python3
"""A replay of the request's own text (score=N ppl_force=1) must not draft from the text still to be written.

    score_force_lookup_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Requires a GPU and a model with an MTP drafter. The text to come is random ids, which nothing can predict: an honest
replay takes about one window a token, one whose lookup has seen the text takes long copies of it.
"""
import pathlib
import random
import subprocess
import sys
import tempfile

COUNT = 200


def windows(proc, ids, first):
    """The decode windows a forced replay of ids[first:] takes (DONE's [windows])."""
    proc.stdin.write(f"GEN 1 score={first - 1} score_top=1 ppl_force=1 {','.join(map(str, ids))}\n")
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            if tokens != ids[first:]:
                raise RuntimeError(f"the replay wrote {len(tokens)} tokens that are not the request's {len(ids) - first}")
            return int(line.split()[16])
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError("engine exited during request")


def main():
    engine, model, *extra = sys.argv[1:]
    rng = random.Random(1)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile(mode="w+") as log:
        for lookup in ("--suffix-draft", "--ngram-draft"):
            other = "--ngram-draft" if lookup == "--suffix-draft" else "--suffix-draft"
            proc = subprocess.Popen([engine, "--serve", "--model", model, "--spec", "8", lookup, "15", other, "0",
                                     "--ppl-out", str(pathlib.Path(tmp) / "rows"), *extra],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
            try:
                if not any(line.startswith("READY") for line in iter(proc.stdout.readline, "")):
                    raise RuntimeError("engine exited before READY")
                for prompt in (300, 2000):   # a long prompt is indexed beside its read, a short one after it
                    ids = [rng.randrange(1000, 30000) for _ in range(prompt + COUNT)]
                    took = windows(proc, ids, prompt)
                    print(f"{lookup}, prompt of {prompt}: {took} windows for {COUNT} tokens")
                    if took < COUNT * 3 // 4:
                        raise RuntimeError(f"{lookup}: {took} windows for {COUNT} random tokens: the lookup has seen them")
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                if proc.wait(timeout=120):
                    raise RuntimeError(f"engine exited with {proc.returncode}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
