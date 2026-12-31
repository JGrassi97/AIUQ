"""Every tracked Python and shell file parses, also those that no other test imports or runs.

The files come from ``git ls-files``: a new file is checked as soon as it is tracked. A script without an extension
(``skill/aiuq/scripts/aiuq``) is recognised by its first line. This is a syntax check only, not a style check.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(rb"%[A-Za-z0-9_.]+%")
SHEBANG = {"python": re.compile(rb"#!.*\bpython[0-9.]*\b"), "shell": re.compile(rb"#!.*\b(ba|da)?sh\b")}
SUFFIX = {".py": "python", ".sh": "shell", ".bash": "shell"}


def language(path):
    """'python', 'shell' or None, from the extension or else the first line."""
    if path.suffix:
        return SUFFIX.get(path.suffix)
    with path.open("rb") as handle:
        first = handle.readline(200)
    return next((name for name, pattern in SHEBANG.items() if pattern.match(first)), None)


def tracked(name):
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    # a file deleted in the working tree is still listed until the deletion is staged
    return [f for f in listed.split("\0") if f and (ROOT / f).is_file() and language(ROOT / f) == name]


PYTHON, SHELL = tracked("python"), tracked("shell")


def test_the_scripts_are_found():
    assert {"runscripts/sim_aifs.py", "tests/test_syntax.py"} <= set(PYTHON)
    assert {"templates/clean.sh", "lib/functions.sh", "skill/aiuq/scripts/aiuq"} <= set(SHELL)


@pytest.mark.parametrize("path", PYTHON)
def test_python_syntax(path):
    compile((ROOT / path).read_bytes(), path, "exec", dont_inherit=True)


@pytest.mark.parametrize("path", SHELL)
def test_shell_syntax(path):
    script = (ROOT / path).read_bytes()
    if path.startswith("templates/"):                       # Autosubmit replaces %NAME% before the job runs
        script = PLACEHOLDER.sub(b"value", script)
    r = subprocess.run(["bash", "-n"], input=script, capture_output=True, env={**os.environ, "LC_ALL": "C"})
    # for an unfinished here-document bash only prints a warning (nothing before version 4), with exit code 0
    assert r.returncode == 0 and not r.stderr, f"{path}: {r.stderr.decode(errors='replace')}"
