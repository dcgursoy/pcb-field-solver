"""How many lines of solver code each change of Phase 5 added, for the table of D-047.

D-036 asks a gain of 10 % of a change, or 15 % if it has more than about 30 lines.

Usage, in a clone with the whole history:
    git show --unified=100000 1b268d5 594b6e1 1203209 86d6061 f48c953 7977d14 \\
        -- cuda src/pcbfield/fdtd_compiled.py |
        uv run --no-sync python analysis/phase5_change_lines.py

These are the six commits that added the changes. The large --unified makes git print each changed
file in full, not only a few lines around each edit. So the script can put every file together as
it was before and after the commit. It reads only this text and does not need git itself.

It counts the lines of code after the commit less those before it. Empty lines, comments and
docstrings do not count. A line with code and a comment does. The counts are printed next to those
of D-047, which are LINES in phase5_session2.py.

Exit status 1 means that a commit is missing in the input or that a count is not that of D-047.
"""

import io
import re
import sys
import tokenize

from phase5_session2 import LINES, LONG

COMMITS = {  # the commit that added each change (D-047)
    "join_probes": "1b268d5",
    "material_table": "594b6e1",
    "mixed_precision": "1203209",
    "shared_memory": "86d6061",
    "pad_rows": "f48c953",
    "one_kernel": "7977d14",
}

# A comment of C++, or a string, so that a // inside a string is not taken for a comment.
CPP_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.DOTALL)
PYTHON_LAYOUT = {
    tokenize.ENCODING,
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
}


def cpp_lines(text):
    """Lines of C++ or CUDA with code on them."""

    def without_comment(match):
        found = match.group()
        return found if found.startswith('"') else "\n" * found.count("\n")

    code = CPP_COMMENT_OR_STRING.sub(without_comment, text)
    return sum(1 for line in code.split("\n") if line.strip())


def python_lines(text):
    """Lines of Python with code on them. A string that is a statement of its own is a docstring."""
    lines = set()
    new_statement = True
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type in PYTHON_LAYOUT:
            new_statement |= token.type == tokenize.NEWLINE
            continue
        if not (new_statement and token.type == tokenize.STRING):
            lines.update(range(token.start[0], token.end[0] + 1))
        new_statement = False
    return len(lines)


def added_lines(shown):
    """{commit: {file: lines of code that it added}} from the output of git show."""
    files = {}  # (commit, file): its lines before and after
    commit = name = None
    in_file = False
    for line in shown.split("\n"):
        if line.startswith("commit "):
            commit, in_file = line.split()[1], False
        elif line.startswith("diff --git "):
            name, in_file = line.split(" b/")[1], False
            files[commit, name] = ([], [])
        elif line.startswith("@@"):
            # One part from line 1 on, or from 0 on for a new file. Otherwise something is left out.
            if in_file or not re.match(r"@@ -[01][, ]", line):
                sys.exit(f"{name} is not shown in full: use git show --unified=100000")
            in_file = True
        elif in_file:
            before, after = files[commit, name]
            if line[:1] in (" ", "-"):
                before.append(line[1:])
            if line[:1] in (" ", "+"):
                after.append(line[1:])

    added = {}
    for (commit, name), versions in files.items():
        count = python_lines if name.endswith(".py") else cpp_lines
        before, after = (count("\n".join(lines) + "\n") for lines in versions)
        added.setdefault(commit, {})[name] = after - before
    return added


def main():
    added = added_lines(sys.stdin.read())
    agree = True
    for change, short in COMMITS.items():
        found = [files for commit, files in added.items() if commit.startswith(short)]
        if not found:
            print(f"{change} {short}: MISSING in the input")
            agree = False
            continue
        total = sum(found[0].values())
        size = "more than" if total > LONG else "at most"
        print(f"{change} {short}: {total} lines, {size} {LONG}; D-047 says {LINES[change]}")
        for name, lines in found[0].items():
            print(f"    {name}: {lines}")
        agree &= total == LINES[change]
    print(f"All six counts are those of D-047: {agree}")
    return 0 if agree else 1


if __name__ == "__main__":
    sys.exit(main())
