"""Tests of analysis/phase5_change_lines.py (D-047) on a small made-up commit.

The six real commits are not read here, because CI has a clone without the history.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

SHOWN = """\
commit 1234567890abcdef
Author: Somebody

    Change two files

diff --git a/cuda/a.h b/cuda/a.h
index 1..2 100644
--- a/cuda/a.h
+++ b/cuda/a.h
@@ -1,4 +1,8 @@
 // a comment
 int one;
-int two;
-int three;
+int two;  // a line that changed counts before and after
+
+/* a comment over
+   two lines */
+const char* url = "http://x";
+int four; int five;
+}
diff --git a/src/b.py b/src/b.py
new file mode 100644
--- /dev/null
+++ b/src/b.py
@@ -0,0 +1,3 @@
+# a comment
+VALUE = 1
+OTHER = 2
"""


@pytest.fixture(scope="module")
def script():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(ROOT / "analysis")  # it imports phase5_session2
        spec = importlib.util.spec_from_file_location(
            "phase5_change_lines", ROOT / "analysis" / "phase5_change_lines.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def test_lines_after_the_commit_less_those_before(script):
    # a.h: one, two, three before; one, two, url, four and five, } after.
    assert script.added_lines(SHOWN) == {"1234567890abcdef": {"cuda/a.h": 2, "src/b.py": 2}}


def test_docstrings_and_comments_of_python_do_not_count(script):
    text = '"""Two\nlines."""\n\n# comment\ndef f(x):\n    """One."""\n'
    text += '    return g(\n        "a",  # b\n    )\n'
    assert script.python_lines(text) == 4  # def, return g(, "a", and )


def test_a_file_that_is_not_shown_in_full_is_refused(script):
    with pytest.raises(SystemExit, match="cuda/a.h is not shown in full"):
        script.added_lines(SHOWN.replace("@@ -1,4 +1,8 @@", "@@ -20,4 +20,8 @@"))
    with pytest.raises(SystemExit, match="cuda/a.h is not shown in full"):
        script.added_lines(SHOWN.replace(" int one;\n", " int one;\n@@ -9,2 +9,7 @@\n"))


def test_a_missing_commit_is_an_error(script, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", script.io.StringIO(SHOWN))
    assert script.main() == 1
    assert "one_kernel 7977d14: MISSING in the input" in capsys.readouterr().out
