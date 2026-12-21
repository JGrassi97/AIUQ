"""AIUQ scorecards from the command line: experiment in the output store -> PDF, with no other step.

    tools/scorecards/scorecard <run> [<run> ...] [--host HOST] [--out DIR] [--keep]

<run> is an experiment folder of the output store (<expid>_<time>, with archive.json and outputs/), or a folder
that contains several of them: every one gets its own scorecard. Paths are on the host that reads the store
(the HPC, default AIUQ_HPC_HOST from ~/.aiuq/config, else felipe); --host local runs everything on this machine.

1. extract.py runs on the host (it reads the outputs and ERA5 on /data) into a temporary folder;
2. metrics.json and fields.npz come back to tools/scorecards/extracts/<stem>/ and the remote folder is deleted;
3. build_real.py writes scorecard_<stem>.html, Google Chrome (headless) prints <out>/scorecard_<stem>.pdf
   (<out>: --out, else AIUQ_SCORECARD_OUT in ~/.aiuq/config, else tools/scorecards/pdf).

Model, checkpoint and initial conditions come from the attributes of the AIUQ outputs; nothing to fill in by hand.
"""
import argparse, json, os, pathlib, shlex, shutil, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
CHROME = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium", "chromium-browser"]
REMOTE_PY = os.environ.get("AIUQ_SCORECARD_PYTHON", "~/.local/bin/uv run -q --no-project --with numpy --with xarray --with netcdf4 python")


def config(key, default):
    f = pathlib.Path.home() / ".aiuq/config"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip().startswith(key + "="): return line.split("=", 1)[1].strip().strip('"')
    return os.environ.get(key, default)


class Host:
    def __init__(self, name):
        self.name = name; self.local = name == "local"
        cm = pathlib.Path.home() / ".ssh/cm"; cm.mkdir(parents=True, exist_ok=True)
        self.opt = ["-o", "ControlMaster=auto", "-o", f"ControlPath={cm}/aiuq-sc-%C", "-o", "ControlPersist=10m"]   # one connection for all steps

    def run(self, cmd, capture=False):
        full = ["bash", "-lc", cmd] if self.local else ["ssh", *self.opt, self.name, cmd]
        r = subprocess.run(full, text=True, capture_output=capture)
        if r.returncode: sys.exit(f"failed on {self.name}: {cmd}\n{(r.stderr or '') if capture else ''}")
        return r.stdout if capture else None

    def put(self, src, dst):
        if self.local: shutil.copy(src, os.path.expanduser(dst))
        else: subprocess.run(["scp", "-q", *self.opt, str(src), f"{self.name}:{dst}"], check=True)

    def get(self, src, dst):
        if self.local: shutil.copy(os.path.expanduser(src), dst)
        else: subprocess.run(["scp", "-q", *self.opt, f"{self.name}:{src}", str(dst)], check=True)


def runs_under(h, path):
    """The experiment folders at or under path (one level down)."""
    out = h.run(f"cd {shlex.quote(path)} && if [ -f archive.json ]; then pwd; else for d in */; do [ -f \"$d/archive.json\" ] && echo \"$PWD/${{d%/}}\"; done; fi", capture=True)
    return [x for x in out.split() if x]


def chrome():
    for c in CHROME:
        if shutil.which(c) or os.path.exists(c): return c
    sys.exit("Google Chrome or Chromium is needed to print the PDF")


def one(h, run, out, keep):
    name = run.rstrip("/").split("/")[-1]; local = HERE / "extracts" / name; local.mkdir(parents=True, exist_ok=True)
    tmp = h.run("mktemp -d -t aiuq-scorecard-XXXXXX", capture=True).strip()
    try:
        h.put(HERE / "extract.py", f"{tmp}/extract.py")
        print(f"[{name}] extracting on {h.name} (ERA5 climatology 1991-2020: about 10 minutes)", flush=True)
        h.run(f"cd {tmp} && {REMOTE_PY} extract.py {shlex.quote(run)} {tmp}/out")
        for f in ("metrics.json", "fields.npz"): h.get(f"{tmp}/out/{f}", local / f)
    finally:
        if not keep: h.run(f"rm -rf {shlex.quote(tmp)}")
    sys.path.insert(0, str(HERE)); import build_real
    html = build_real.main(str(local))
    pdf = out / html.name.replace(".html", ".pdf")
    subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    m = json.loads((local / "metrics.json").read_text())
    print(f"[{name}] {pdf}  ({m['model']} {m['checkpoint']} from {m['ics']}, {len(m['starts'])} starts, {m['members']} members)")
    return pdf


def main():
    a = argparse.ArgumentParser(description="AIUQ scorecards: output store -> PDF", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    a.add_argument("runs", nargs="+", help="experiment folder(s) in the output store, or folders that contain them")
    a.add_argument("--host", default=config("AIUQ_HPC_HOST", "felipe"), help="host that reads the store ('local' for this machine)")
    a.add_argument("--out", default=os.path.expanduser(config("AIUQ_SCORECARD_OUT", str(HERE / "pdf"))),
                   help="folder for the PDFs (default AIUQ_SCORECARD_OUT in ~/.aiuq/config, else tools/scorecards/pdf)")
    a.add_argument("--keep", action="store_true", help="keep the temporary folder on the host")
    x = a.parse_args(); h = Host(x.host); out = pathlib.Path(x.out); out.mkdir(parents=True, exist_ok=True)
    runs = [r for p in x.runs for r in runs_under(h, p)]
    if not runs: sys.exit("no experiment folder (with archive.json) found")
    done = [one(h, r, out, x.keep) for r in runs]
    print(f"{len(done)} scorecard(s) in {out}")


if __name__ == "__main__":
    main()
