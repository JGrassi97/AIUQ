"""ssh access to the HPC host through one persistent ControlMaster connection.

Helper scripts are streamed over stdin (``python3 - <b64 json>``), so nothing is
installed remotely. All remote commands are read-only.
"""
import base64
import json
import shlex
import subprocess
import threading

from . import settings

# At most two ssh sessions at a time (one collector cycle + one preview).
_SEM = threading.BoundedSemaphore(2)


def ssh_base():
    settings.SSH_CONTROL_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={settings.SSH_CONTROL_DIR}/%C",
        "-o", "ControlPersist=15m",
        f"{settings.REMOTE_USER}@{settings.REMOTE_HOST}",
    ]


class RemoteError(RuntimeError):
    pass


# Script and request both travel over stdin (requests can be far larger than the argument
# limit, e.g. a hindcast over a thousand files). The bootstrap splits them and runs the script.
_SEP = b"\n#--AIUQ-REQUEST--\n"
_BOOT = ("import sys;d=sys.stdin.buffer.read();i=d.index(%r);"
         "sys.argv=['helper',d[i+%d:].decode()];"
         "exec(compile(d[:i],'helper','exec'),{'__name__':'__main__'})") % (_SEP, len(_SEP))


# The helpers that read outputs (hpc_preview.py, and the compression tag of hpc_probe.py) need netCDF4 and
# numpy on the HPC. The first `python3` of a login shell is not always one that has them: a conda base
# environment in ~/.bashrc, for one, comes before the system Python. Unless AIUQ_REMOTE_PYTHON is set, the
# first interpreter below that imports both is used (found once, again after a failure); none: `python3`.
_CANDIDATES = "python3 /usr/bin/python3 /usr/bin/python3.* /usr/local/bin/python3 /usr/local/bin/python3.*"
_FIND = ("for p in %s; do case $p in *-config|*\\**) continue;; esac; "
         "command -v $p >/dev/null 2>&1 || continue; "
         "$p -c 'import sys, numpy, netCDF4; print(sys.executable)' 2>/dev/null && exit 0; done; exit 1") % _CANDIDATES
_python = {"path": None}
_find_lock = threading.Lock()


def remote_python():
    """Interpreter for the helpers on the HPC host: AIUQ_REMOTE_PYTHON when set, else the one found by _FIND."""
    if settings.REMOTE_PYTHON:
        return settings.REMOTE_PYTHON
    with _find_lock:
        if _python["path"] is None:
            try:
                proc = subprocess.run(ssh_base() + [_FIND], capture_output=True, timeout=30)  # a script for the remote shell
            except subprocess.TimeoutExpired:
                return "python3"  # not remembered: try again next time
            if proc.returncode == 255:  # ssh itself failed: say nothing about the host's Pythons
                return "python3"
            out = proc.stdout.decode("utf-8", "replace").strip().splitlines()
            _python["path"] = out[-1] if proc.returncode == 0 and out else "python3"
        return _python["path"]


def run_helper(script_name, payload, timeout=None):
    if not settings.REMOTE_HOST:
        raise RemoteError(f"no HPC host: {settings.not_set('AIUQ_REMOTE_HOST')}")
    script = (settings.HELPERS / script_name).read_bytes()
    arg = base64.b64encode(json.dumps(payload).encode())
    python = remote_python()
    cmd = ssh_base() + [shlex.quote(python), "-c", shlex.quote(_BOOT)]  # ssh hands this to the remote shell
    with _SEM:
        try:
            proc = subprocess.run(cmd, input=script + _SEP + arg, capture_output=True,
                                  timeout=timeout or settings.REMOTE_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise RemoteError(f"ssh {settings.REMOTE_HOST}: timeout after {exc.timeout}s") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        msg = f"ssh {settings.REMOTE_HOST} exit {proc.returncode}: " + " | ".join(err[-5:])
        if any("ModuleNotFoundError" in line for line in err[-5:]):
            if not settings.REMOTE_PYTHON:
                _python["path"] = None  # the host changed: look again next time
            msg += (f" ({python} on {settings.REMOTE_HOST} lacks netCDF4/numpy: set AIUQ_REMOTE_PYTHON to a Python"
                    f" that has them in {settings.ENV_FILE})")
        raise RemoteError(msg)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RemoteError(f"bad JSON from {script_name}: {proc.stdout[:200]!r}") from exc
