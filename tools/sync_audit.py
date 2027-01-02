#!/usr/bin/env python3
"""Lists the fork's own code lines that an upstream sync did not keep.

    python3 tools/sync_audit.py FORK UPSTREAM [RESULT]      # the files, most lines lost first
    python3 tools/sync_audit.py FORK UPSTREAM [RESULT] --show PATH   # the lost lines of one file

FORK is the fork's tip before the sync, UPSTREAM the upstream revision merged in, RESULT the sync branch (HEAD when
left out). A merge that takes upstream's side of a file both had changed drops the fork's change without a conflict
and without a failing test. For every code file both sides changed since their merge base, this compares the lines
the fork had added with RESULT and prints the files where some are gone, with whether the file is now upstream's
byte for byte.

A listed file is a question, not a defect: upstream may carry the same change in other words, or the line may have
moved to another file. Each one is read and answered before the sync merges (AGENTS.md, "Upstream syncs").

An empty list is not proof that every fork line survived. Only files both sides changed are compared (a file upstream
renamed or deleted counts: it is listed under its old path with every line lost), documents are left out, and so are
comments and lines under MIN_CHARS characters, which match by chance. Two losses it cannot list at all: code the fork
needs that was already in the merge base and that upstream removed (the fork added no line, so none is missing), and a
change upstream made and then lost in a merge of its own. A count is not a verdict either: where upstream split a
file, the lines that moved to the new file count as lost. Reads the repository only; exits 0 with its list, 1 when a
revision does not resolve or git fails.
"""
import argparse
import subprocess
import sys

CODE = ("src/", "include/", "cmake/", "serve/", "tools/", "tests/")
DOCS = (".md", ".txt", ".rst")             # documents inside those folders are not code
NOT_CODE = ("//", "#", "*", "/*", '"""')   # a line that starts so is a comment or a directive
MIN_CHARS = 24                             # shorter lines (braces, returns) match by chance


def git(*args, ok=(0,)):
    run = subprocess.run(["git", "-c", "core.quotePath=false", *args], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    if run.returncode not in ok:
        sys.exit("sync_audit: git %s failed: %s" % (" ".join(args), run.stderr.strip()))
    return run.stdout


def revision(name):
    return git("rev-parse", "--verify", "--quiet", name + "^{commit}", ok=(0, 1)).strip()


def changed(base, rev):
    # no rename detection: a file upstream moved stays under the path the fork changed
    return set(git("diff", "--name-only", "--no-renames", "-z", base, rev).split("\0")) - {""}


def blob(rev, path):
    """The blob id of `path` at `rev`, or "" when the file is not there."""
    return git("rev-parse", "--verify", "--quiet", "%s:%s" % (rev, path), ok=(0, 1)).strip()


def fork_lines(base, fork, path):
    out = git("diff", "--no-color", "--no-ext-diff", "--no-renames", "-U0", base, fork, "--", path).split("\n")
    added = [l[1:].strip() for l in out if l.startswith("+") and not l.startswith("+++")]
    return [l for l in added if len(l) >= MIN_CHARS and not l.startswith(NOT_CODE)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fork")
    ap.add_argument("upstream")
    ap.add_argument("result", nargs="?", default="HEAD")
    ap.add_argument("--show", metavar="PATH", help="print the lost lines of this file")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # paths print the same on every platform
    for name in (a.fork, a.upstream, a.result):
        if not revision(name):
            sys.exit("sync_audit: %s is not a revision of this repository" % name)
    base = git("merge-base", a.fork, a.upstream, ok=(0, 1)).strip()
    if not base:
        sys.exit("sync_audit: no merge base of %s and %s" % (a.fork, a.upstream))
    both = sorted(f for f in changed(base, a.fork) & changed(base, a.upstream)
                  if (f.startswith(CODE) or f == "CMakeLists.txt") and not f.endswith(DOCS))
    rows = []
    for f in both:
        added = fork_lines(base, a.fork, f)
        there = blob(a.result, f)      # "" when the sync no longer has the file: every fork line counts as lost
        kept = set(l.strip() for l in git("cat-file", "blob", there).split("\n")) if there else set()
        lost = [l for l in added if l not in kept]
        if not lost:
            continue
        if a.show == f:
            print("\n".join(lost))
            return
        same = "gone" if not there else "yes" if there == blob(a.upstream, f) else "no"
        rows.append((len(lost), len(added), same, f))
    if a.show:
        print("sync_audit: %s lost no fork line" % a.show)
        return
    print("merge base %s: %d code files changed on both sides, %d lost fork lines" % (base[:9], len(both), len(rows)))
    print("lost / added  upstream's file  path")
    for lost, added, same, f in sorted(rows, reverse=True):
        print("%4d / %-5d  %-15s  %s" % (lost, added, same, f))


if __name__ == "__main__":
    main()
