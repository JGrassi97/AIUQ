"""Stand-ins for the commands that templates/store.sh and templates/archive.sh call (tests/test_store_jobs.py).

Run as ``python store_stand_ins.py SANDBOX NAME ARGS...``. ``SANDBOX/real`` links to the tools of this machine.
Nothing here opens a connection: ``ssh`` runs the command on this machine, after checking the host and every path in
it. A path outside SANDBOX stops ``ssh``, ``rsync`` and ``rm`` with REFUSED before anything runs.

``SANDBOX/faults.json`` makes rsync go wrong (see ``rsync``); ``SANDBOX/queue`` holds what squeue prints.
"""
import json
import os
import shlex
import subprocess
import sys
import tempfile

HOST, USER = "hpc.invalid", "tester"                                       # .invalid never resolves (RFC 2606)
REFUSED = 97
SANDBOX = ""


def refuse(why):
    print(f"REFUSED by the stand-in: {why}", file=sys.stderr)
    sys.exit(REFUSED)


def inside(path):
    """True for a path strictly below the sandbox. The last component is not followed: rm removes the link itself."""
    path = os.path.join(os.getcwd(), path).rstrip("/")
    if os.path.basename(path) in ("", ".", ".."):
        return False
    path = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
    return path.startswith(os.path.realpath(SANDBOX) + os.sep)


def real(name, args):
    sys.stdout.flush()
    os.execv(os.path.join(SANDBOX, "real", name), [name, *args])


def ssh(args):
    user = None
    while args and args[0].startswith("-"):
        if args[0] == "-l":                                                # how GNU rsync passes user@host
            user = args[1]
        elif args[0] != "-o":
            refuse(f"ssh option {args[0]}")
        args = args[2:]
    target, command = args[0], " ".join(args[1:])                          # ssh joins the words, a shell reads them
    if (f"{user}@{target}" if user else target) != f"{USER}@{HOST}":
        refuse(f"host {target}")
    if not command or any(c in command for c in "$`~"):
        refuse(f"cannot check the paths of: {command}")
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split, lexer.commenters = True, ""
    for word in lexer:
        path = word.split("=", 1)[1] if word.startswith("-") and "=" in word else word
        if ".." in path.split("/") or (path.startswith("/") and path != "/dev/null"
                                       and not (inside(path) and inside(os.path.realpath(path)))):
            refuse(f"path {path}")
    os.chdir(os.path.join(SANDBOX, "hpc"))
    real("bash", ["-c", command])


def rsync(args):
    """The real rsync, then the fault asked for by faults.json: {"copy": KIND, "file": PATH, "check": HOW}.

    PATH is relative to the experiment folder. KIND: ``failed`` (interrupted before the file, exit code 23),
    ``incomplete`` (file missing, exit code 0), ``truncated`` (shorter) or ``changed`` (same size, other content and
    time). HOW, for the second pass (--dry-run): ``fails`` stops it like a lost connection, ``silent`` makes it report
    nothing to copy.
    """
    if "--server" in args:                                                 # the other end, checked by ssh
        real("rsync", args)
    dest = args[-1]
    sources = [a for a in args if a.startswith(f"{USER}@{HOST}:")]
    others = [a for a in args if a.startswith("/")]                        # --files-from is relative or below TMPDIR
    if len(sources) != 1 or others != [dest] or not inside(dest):
        refuse(f"rsync {args}")
    faults = {}
    if os.path.exists(os.path.join(SANDBOX, "faults.json")):
        with open(os.path.join(SANDBOX, "faults.json")) as fh:
            faults = json.load(fh)
    if "--dry-run" in args:
        if faults.get("check") == "fails":
            print("rsync stand-in: connection lost", file=sys.stderr)
            sys.exit(255)
        if faults.get("check") == "silent":
            sys.exit(0)
        real("rsync", args)
    code = subprocess.run([os.path.join(SANDBOX, "real/rsync"), *args]).returncode
    sub, _, rel = faults.get("file", "").partition("/")
    if code or sub != os.path.basename(dest.rstrip("/")):
        sys.exit(code)
    path, kind = os.path.join(dest, rel), faults["copy"]
    if kind in ("failed", "incomplete"):
        os.remove(path)
    else:
        with open(path, "rb") as fh:
            data = fh.read()
        with open(path, "wb") as fh:
            fh.write(data[:-1] if kind == "truncated" else bytes(b ^ 1 for b in data))
        os.utime(path, (1, 1))
    sys.exit(23 if kind == "failed" else 0)


def rm(args):
    for path in args[args.index("--") + 1:] if "--" in args else [a for a in args if not a.startswith("-")]:
        if not inside(path):
            refuse(f"rm {path}")
    real("rm", args)


def find(args):
    # archive.sh leaves out '*/tmp/*', and the temporary folder of pytest is usually below /tmp: search from inside.
    os.chdir(SANDBOX)
    real("find", [a[len(SANDBOX) + 1:] if a.startswith(SANDBOX + "/") else a for a in args])


def squeue(args):
    with open(os.path.join(SANDBOX, "queue")) as fh:
        print(fh.read(), end="")


def mktemp(args):                                                          # on macOS it does not follow TMPDIR
    if args:
        refuse(f"mktemp {args}")
    fd, path = tempfile.mkstemp(dir=os.path.join(SANDBOX, "tmp"))
    os.close(fd)
    print(path)


# ---------------------------------------------------------------- only where the machine has no GNU/util-linux tool

def xargs(args):
    if args[:3] != ["-r", "-d", "\\n"]:
        refuse(f"xargs {args}")
    items = [line for line in sys.stdin.read().split("\n") if line]
    sys.exit(subprocess.run([*args[3:], *items]).returncode if items else 0)


def flock(args):
    import fcntl
    fcntl.flock(int(args[0]), fcntl.LOCK_EX)                               # the lock belongs to the caller's open file


if __name__ == "__main__":
    SANDBOX = sys.argv[1]
    {f.__name__: f for f in (ssh, rsync, rm, find, squeue, mktemp, xargs, flock)}[sys.argv[2]](sys.argv[3:])
