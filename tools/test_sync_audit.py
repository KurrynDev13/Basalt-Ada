"""Tests for sync_audit on a small repository: a merge that takes upstream's side of a file both sides changed lists
the file and its lost lines, a file whose fork lines survive is not listed, a file upstream renamed is listed under
its old path, git's colour and path quoting do not change the list, and a wrong revision is an error."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "sync_audit.py"
FORK_LINE = "const int fork_only_margin = shallow_ring_bytes(chunk);"
KEPT_LINE = "const int fork_kept_value = lookup_of_the_fork(chunk);"


class SyncAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
                        GIT_COMMITTER_EMAIL="t@example.invalid", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        self.git("init", "-q", "-b", "upstream")
        self.write("src/lost.cpp", "int a = 1;\nint b = 2;\n")
        self.write("src/kept.cpp", "int c = 3;\nint d = 4;\n")
        self.write("docs/note.md", "one\n")
        self.write("src/moved.cpp", "".join("int m%d = %d;\n" % (i, i) for i in range(40)))
        self.write("src/café.cpp", "int e = 5;\n")
        self.write("tools/README.md", "a page\n")
        self.commit("base")
        self.git("checkout", "-q", "-b", "fork")
        self.write("src/lost.cpp", "int a = 1;\n" + FORK_LINE + "\nint b = 2;\n")
        self.write("src/kept.cpp", "int c = 3;\n" + KEPT_LINE + "\nint d = 4;\n")
        self.write("docs/note.md", "one\na fork line that is long enough to count\n")
        self.write("src/moved.cpp", "".join("int m%d = %d;\n" % (i, i) for i in range(40)) + FORK_LINE + "\n")
        self.write("src/café.cpp", "int e = 5;\n" + FORK_LINE + "\n")
        self.write("tools/README.md", "a page\na fork line that is long enough to count\n")
        self.commit("fork work")
        self.git("checkout", "-q", "upstream")
        self.write("src/lost.cpp", "int a = 10;\nint b = 20;\nint rewritten_by_upstream = a + b;\n")
        self.write("src/kept.cpp", "int c = 3;\nint d = 4;\nint appended_by_upstream = c + d;\n")
        self.write("docs/note.md", "two\n")
        self.git("mv", "src/moved.cpp", "src/renamed.cpp")
        self.write("src/renamed.cpp", "".join("int m%d = %d;\n" % (i, i) for i in range(40)) + "int upstream_tail = 1;\n")
        self.write("src/café.cpp", "int e = 50;\n")
        self.write("tools/README.md", "another page\n")
        self.commit("upstream work")
        # the sync: upstream's side of the rewritten file, both sides of the other
        self.git("checkout", "-q", "-b", "sync", "fork")
        self.git("merge", "-q", "--no-commit", "-X", "theirs", "upstream", check=False)
        self.git("checkout", "upstream", "--", "src/lost.cpp", "docs/note.md", "src/café.cpp", "tools/README.md",
                 "src/renamed.cpp")
        if (self.repo / "src/moved.cpp").exists():
            self.git("rm", "-q", "-f", "src/moved.cpp")
        self.write("src/kept.cpp", "int c = 3;\n" + KEPT_LINE + "\nint d = 4;\nint appended_by_upstream = c + d;\n")
        self.commit("sync")

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args, check=True):
        return subprocess.run(["git", *args], cwd=self.repo, env=self.env, check=check, capture_output=True, text=True)

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def audit(self, *args, revs=("fork", "upstream", "sync"), code=0):
        run = subprocess.run([sys.executable, str(TOOL), *revs, *args], cwd=self.repo, env=self.env,
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, code, run.stderr)
        return run.stdout if code == 0 else run.stderr

    def row(self, out, path):
        rows = [l for l in out.splitlines() if l.endswith(path)]
        self.assertEqual(len(rows), 1, out)
        return rows[0].split()[:4]

    def test_lists_the_file_that_lost_its_fork_line(self):
        out = self.audit()
        self.assertIn("4 code files changed on both sides, 3 lost fork lines", out)
        self.assertEqual(self.row(out, "src/lost.cpp"), ["1", "/", "1", "yes"])

    def test_lists_a_file_upstream_renamed_under_its_old_path(self):
        self.assertEqual(self.row(self.audit(), "src/moved.cpp"), ["1", "/", "1", "gone"])
        self.assertEqual(self.audit("--show", "src/moved.cpp").strip(), FORK_LINE)

    def test_a_path_git_would_quote_is_listed(self):
        self.assertEqual(self.row(self.audit(), "src/café.cpp"), ["1", "/", "1", "yes"])

    def test_forced_colour_does_not_empty_the_list(self):
        self.env["GIT_CONFIG_COUNT"] = "1"
        self.env["GIT_CONFIG_KEY_0"] = "color.ui"
        self.env["GIT_CONFIG_VALUE_0"] = "always"
        self.assertEqual(self.row(self.audit(), "src/lost.cpp"), ["1", "/", "1", "yes"])

    def test_a_wrong_revision_is_an_error(self):
        err = self.audit(revs=("fork", "upstream", "no-such-branch"), code=1)
        self.assertIn("no-such-branch is not a revision", err)

    def test_leaves_out_a_kept_line_and_a_document(self):
        out = self.audit()
        self.assertNotIn("src/kept.cpp", out)
        self.assertNotIn("docs/note.md", out)
        self.assertNotIn("tools/README.md", out)

    def test_show_prints_the_lost_lines(self):
        self.assertEqual(self.audit("--show", "src/lost.cpp").strip(), FORK_LINE)
        self.assertIn("lost no fork line", self.audit("--show", "src/kept.cpp"))


if __name__ == "__main__":
    unittest.main()
