"""Which Python the dashboard runs its helper scripts with on the HPC host (aiuq_dash.remote).

The first `python3` of a login shell may be a conda base environment without netCDF4 and numpy (felipe,
December 2026): the maps of the Data tab then failed with ModuleNotFoundError. No ssh here: subprocess.run is
replaced by a fake that records the commands."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def remote(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "dashboard"))
    monkeypatch.setenv("AIUQ_REMOTE_HOST", "hpc.example.org")
    monkeypatch.setenv("AIUQ_SSH_CONTROL_DIR", str(tmp_path / "cm"))
    monkeypatch.delenv("AIUQ_REMOTE_PYTHON", raising=False)
    for name in [n for n in sys.modules if n == "aiuq_dash" or n.startswith("aiuq_dash.")]:
        monkeypatch.delitem(sys.modules, name)
    from aiuq_dash import remote as module
    return module


class FakeSsh:
    """Answers the search for a Python with `found` (None: nothing found) and every helper with `helper`."""

    def __init__(self, found="/usr/bin/python3", helper=(0, b'{"ok": true}', b"")):
        self.found, self.helper, self.calls = found, helper, []

    def __call__(self, cmd, input=None, capture_output=True, timeout=None):
        self.calls.append(cmd)
        if input is None:  # the search
            ok = self.found is not None
            return subprocess.CompletedProcess(cmd, 0 if ok else 1, (self.found or "").encode() + b"\n", b"")
        code, out, err = self.helper
        return subprocess.CompletedProcess(cmd, code, out, err)


def helper_python(cmd):
    return cmd[cmd.index("-c") - 1]


def test_uses_the_python_that_has_netcdf4(remote, monkeypatch):
    fake = FakeSsh(found="/usr/bin/python3")
    monkeypatch.setattr(remote.subprocess, "run", fake)
    assert remote.run_helper("hpc_preview.py", {"path": "x"}) == {"ok": True}
    assert remote.run_helper("hpc_probe.py", {}) == {"ok": True}
    searches = [c for c in fake.calls if "-c" not in c]
    assert len(searches) == 1, "the search runs once, not before every helper"
    assert "import sys, numpy, netCDF4" in searches[0][-1]
    assert [helper_python(c) for c in fake.calls if "-c" in c] == ["/usr/bin/python3", "/usr/bin/python3"]


def test_falls_back_to_python3_when_none_has_netcdf4(remote, monkeypatch):
    monkeypatch.setattr(remote.subprocess, "run", FakeSsh(found=None))
    assert remote.remote_python() == "python3"


def test_setting_wins_and_skips_the_search(remote, monkeypatch):
    monkeypatch.setattr(remote.settings, "REMOTE_PYTHON", "/opt/py/bin/python")
    fake = FakeSsh()
    monkeypatch.setattr(remote.subprocess, "run", fake)
    remote.run_helper("hpc_preview.py", {})
    assert len(fake.calls) == 1 and helper_python(fake.calls[0]) == "/opt/py/bin/python"


def test_ssh_failure_is_not_remembered(remote, monkeypatch):
    def down(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 255, b"", b"Connection refused")
    monkeypatch.setattr(remote.subprocess, "run", down)
    assert remote.remote_python() == "python3"
    monkeypatch.setattr(remote.subprocess, "run", FakeSsh(found="/usr/bin/python3.12"))
    assert remote.remote_python() == "/usr/bin/python3.12"


def test_missing_module_names_the_fix_and_searches_again(remote, monkeypatch):
    err = b"Traceback (most recent call last):\n  File \"helper\", line 13\nModuleNotFoundError: No module named 'netCDF4'"
    fake = FakeSsh(found="/usr/bin/python3", helper=(1, b"", err))
    monkeypatch.setattr(remote.subprocess, "run", fake)
    with pytest.raises(remote.RemoteError, match="AIUQ_REMOTE_PYTHON"):
        remote.run_helper("hpc_preview.py", {})
    fake.found, fake.helper = "/usr/bin/python3.12", (0, b"{}", b"")
    remote.run_helper("hpc_preview.py", {})
    assert helper_python(fake.calls[-1]) == "/usr/bin/python3.12"
