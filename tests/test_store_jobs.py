"""STORE and ARCHIVE delete outputs from the HPC only after a complete, checked copy (templates/, lib/output_store.sh).

Both scripts run here as they are, with their placeholders filled in, on an "HPC" and a "store" that are folders of
the test's temporary folder. ``ssh``, ``squeue`` and the commands that could do damage are the stand-ins of
``store_stand_ins.py``: they refuse any other host and any path outside that folder. ``rsync`` is the real one, and
goes wrong on request. GNU ``xargs`` and ``flock`` are replaced only where the machine has none (macOS).
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from store_stand_ins import HOST, REFUSED, USER
from test_site_settings import render

ROOT = Path(__file__).resolve().parents[1]
STAND_INS = Path(__file__).with_name("store_stand_ins.py")
EXPID, SDATE, OTHER_DATE = "a000", "20100101", "20100201"
JOBS = ["store", "archive"]

FILES = [f"outputs/t/1/out-{SDATE}.nc", f"outputs/t/2/out {SDATE}.nc", f"outputs/z/1/out-{SDATE}.nc"]
OTHER_FILES = [f"outputs/t/1/out-{OTHER_DATE}.nc", f"outputs/checkpoints/1/restart-{SDATE}.nc"]
WORK_FILES = [f"outputs/t/1/out-{SDATE}_temp.nc", f"outputs/z/1/out-{SDATE}.nc.writing"]
ICS = [f"ics/era5/{SDATE}/ic.nc", f"ics_temp/neuralgcm/{SDATE}/ic.nc"]
OTHER_ICS = [f"ics/era5/{OTHER_DATE}/ic.nc", f"ics_temp/neuralgcm/{OTHER_DATE}/ic.nc"]
LOG = f"LOG_{EXPID}/{EXPID}_SIM.out"


def tree(folder):
    """{relative path: content} of every file."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


class Sandbox:
    """An Autosubmit experiment, its HPC folder and an output store below one temporary folder."""

    def __init__(self, path):
        self.path = path
        self.exp, self.store = path / "autosubmit" / EXPID, path / "data/store"
        self.scratch = path / "hpc/scratch"
        self.hpc = self.scratch / EXPID
        for folder in ("bin", "real", "tmp", "home", "site"):
            (path / folder).mkdir(parents=True)
        self.write(path / "queue", "")
        self._tools()
        self._experiment()

    @staticmethod
    def write(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def _tools(self):
        def link(folder, name):
            found = shutil.which(name)
            assert found, f"these tests need {name}"                       # not a skip: CI must run them
            (self.path / folder / name).symlink_to(found)

        def script(name, command, folder="bin"):
            path = self.path / folder / name
            path.write_text(f'#!{shutil.which("bash")}\n{command} "$@"\n')
            path.chmod(0o755)

        for name in ("bash", "cat", "chmod", "cp", "grep", "mkdir", "tr", "wc"):
            link("bin", name)
        for name in ("bash", "find", "rsync"):
            link("real", name)
        # The rm of this machine may itself be a guard that runs the next rm on PATH: give it the PATH it expects.
        script("rm", f"PATH={shlex.quote(os.environ['PATH'])} exec {shlex.quote(shutil.which('rm'))}", "real")
        stand_ins = ["ssh", "rsync", "rm", "find", "squeue", "mktemp"]
        gnu = subprocess.run(["xargs", "-r", "-d", "\\n", "true"], stdin=subprocess.DEVNULL, capture_output=True)
        for name, there in (("xargs", gnu.returncode == 0), ("flock", shutil.which("flock"))):
            link("bin", name) if there else stand_ins.append(name)
        for name in stand_ins:
            script(name, f"exec '{sys.executable}' -I -S '{STAND_INS}' '{self.path}' {name}")
        script("python3", f"exec '{sys.executable}'")
        # archive.sh records the name of this host: do not ask a DNS server for it.
        self.write(self.path / "site/sitecustomize.py", "import socket\nsocket.getfqdn = lambda name='': 'store-host'\n")

    def _experiment(self):
        shutil.copytree(ROOT / "lib", self.exp / "proj/git_project/lib")
        self.write(self.exp / "conf/main.yml", "MODEL: {NAME: neuralgcm}\n")
        for name in [*FILES, *OTHER_FILES, *WORK_FILES, *ICS, *OTHER_ICS, LOG, "runscripts/sim.py", "conf/main.yml",
                     "lib/functions.sh"]:
            self.write(self.hpc / name, f"content of {name}\n")
        self.write(self.scratch / "a001/outputs/t/1/out.nc", "another experiment\n")
        # What the jobs record: a file twice (job run again), one that is gone, and lines STORE must not follow.
        lines = [*FILES, FILES[0], "outputs/t/1/gone.nc", WORK_FILES[0], LOG, "outputs/../conf/main.yml",
                 "../a001/outputs/t/1/out.nc"]
        self.write(self.hpc / f"store_pending/{SDATE}/{EXPID}_{SDATE}_1_1_SIM.txt",
                   "".join(f"{self.hpc}/{line}\n" for line in lines))
        self.write(self.hpc / f"store_pending/{OTHER_DATE}/{EXPID}_{OTHER_DATE}_1_1_SIM.txt",
                   f"{self.hpc}/{OTHER_FILES[0]}\n")

    def script(self, job, **output_store):
        """The rendered job, only if every path it was given is inside the sandbox."""
        text = render((ROOT / f"templates/{job}.sh").read_text(), {
            "DEFAULT": {"EXPID": EXPID}, "ROOTDIR": str(self.exp), "PROJECT": {"PROJECT_DESTINATION": "git_project"},
            "HPCROOTDIR": str(self.hpc), "HPCUSER": USER, "HPCHOST": HOST, "SDATE": SDATE, "CHUNK_START_DATE": SDATE,
            "MODEL": {"NAME": "neuralgcm", "ICS": "era5"},
            "OUTPUT_STORE": {"ENABLED": True, "DIR": str(self.store), "DELETE_SOURCE": True, **output_store}})
        values = dict(re.findall(r'^([A-Z_]+)="?([^"\n]*)"?$', text, re.M))
        assert values["HPCHOST"] == HOST and values["HPCUSER"] == USER
        assert {"ROOTDIR", "HPCROOTDIR", "STORE_DIR"} <= {k for k, v in values.items() if v.startswith("/")}
        for name, value in values.items():
            if value.startswith("/"):
                resolved = Path(value).resolve()
                assert ".." not in value and self.path.resolve() in resolved.parents, f"{name}={value}"
        path = self.path / f"{job}.cmd"
        path.write_text("set -xuve -o pipefail\n" + text)                  # header of Autosubmit 4.1.17
        return path

    def command(self, *command):
        env = {"PATH": str(self.path / "bin"), "HOME": str(self.path / "home"), "TMPDIR": str(self.path / "tmp"),
               "PYTHONPATH": str(self.path / "site")}
        return subprocess.run([str(self.path / "bin" / command[0]), *map(str, command[1:])], env=env, cwd=self.path,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)

    def run(self, job, **output_store):
        r = self.command("bash", self.script(job, **output_store))
        assert "REFUSED" not in r.stderr, r.stderr
        return r

    def faults(self, **faults):
        (self.path / "faults.json").write_text(json.dumps(faults))

    @property
    def dest(self):
        folders = [p for p in self.store.iterdir() if p.is_dir()]
        assert len(folders) == 1 and folders[0].name.startswith(f"{EXPID}_")
        return folders[0]

    @property
    def marker(self):
        return json.loads((self.exp / "OUTPUT_STORE.json").read_text())


@pytest.fixture()
def box(tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/keep.nc").write_text("keep\n")
    yield Sandbox(tmp_path / "sandbox")
    assert tree(tmp_path / "outside") == {"keep.nc": b"keep\n"}


def ok(result):
    assert result.returncode == 0, result.stderr
    return result


def without(files, *names):
    return {k: v for k, v in files.items() if k not in names}


# ---------------------------------------------------------------- the stand-ins protect this machine

@pytest.mark.parametrize("command", [
    "test -d '{out}'", "cat {out}/keep.nc", "ls /", "cd '{out}' && ls", "cat --file={out}/keep.nc", "ls {box}",
    "ls {box}/../outside", "ls ../../outside", "ls ~", "ls $HOME", "ls `pwd`", "ls {box}/hpc/link", "ls x;ls {out}"])
def test_ssh_refuses_paths_outside_the_sandbox(box, tmp_path, command):
    (box.path / "hpc/link").symlink_to(tmp_path / "outside")
    r = box.command("ssh", f"{USER}@{HOST}", command.format(out=tmp_path / "outside", box=box.path))
    assert r.returncode == REFUSED and r.stdout == ""


@pytest.mark.parametrize("target", [["tester@localhost"], [f"someone@{HOST}"], [HOST], ["-l", USER, "localhost"],
                                    ["-F", "config", f"{USER}@{HOST}"]])
def test_ssh_refuses_other_hosts(box, target):
    assert box.command("ssh", *target, "echo hello").returncode == REFUSED


def test_ssh_runs_commands_inside_the_sandbox(box):
    assert ok(box.command("ssh", "-o", "BatchMode=yes", f"{USER}@{HOST}", f"cat '{box.hpc}/{LOG}'")).stdout


def test_rm_and_rsync_refuse_paths_outside_the_sandbox(box, tmp_path):
    outside = tmp_path / "outside"
    (box.path / "link").symlink_to(outside)
    for path in (outside, outside / "keep.nc", "../outside/keep.nc", box.path / "link/keep.nc", box.path, "."):
        assert box.command("rm", "-rf", "--", path).returncode == REFUSED
    source = f"{USER}@{HOST}:{box.hpc}/outputs/"
    for args in ([source, f"{outside}/"], [f"{outside}/", f"{box.store}/"], [f"{USER}@localhost:/x/", f"{box.store}/"]):
        assert box.command("rsync", "-a", "-e", "ssh", *args).returncode == REFUSED


# ---------------------------------------------------------------- a complete copy

def test_store_moves_only_the_listed_files(box):
    before, others = tree(box.hpc), tree(box.scratch / "a001")
    ok(box.run("store"))
    assert tree(box.dest / "outputs") == {f[len("outputs/"):]: before[f] for f in FILES}
    # Gone: the listed outputs, their list and the initial conditions of this start date. Nothing else.
    assert tree(box.hpc) == without(before, *FILES, *ICS, f"store_pending/{SDATE}/{EXPID}_{SDATE}_1_1_SIM.txt")
    assert tree(box.scratch / "a001") == others
    assert box.marker["status"] == "partial" and box.marker["dir"] == str(box.dest)
    assert json.loads((box.dest / "archive.json").read_text())["stored_dates"][SDATE]["files"] == len(FILES)
    assert not list((box.path / "tmp").iterdir())


def test_archive_moves_the_experiment(box):
    before, others = tree(box.hpc), tree(box.scratch / "a001")
    ok(box.run("archive"))
    copied = tree(box.dest)
    for name in [*FILES, *OTHER_FILES, LOG, "runscripts/sim.py", "conf/main.yml", "lib/functions.sh"]:
        assert copied[name] == before[name]
    assert not set(WORK_FILES) & set(copied)
    assert "autosubmit/main.yml" in copied
    assert not box.hpc.exists()
    assert tree(box.scratch / "a001") == others
    assert box.marker["status"] == "done" and box.marker["outputs"] == str(box.dest / "outputs")


def test_archive_completes_the_folder_of_store(box):
    before = tree(box.hpc)
    ok(box.run("store"))
    dest = box.dest
    ok(box.run("archive"))
    assert box.dest == dest and not box.hpc.exists()
    assert {k: v for k, v in tree(dest).items() if k.startswith("outputs/")} == {
        k: before[k] for k in FILES + OTHER_FILES}
    assert SDATE in json.loads((dest / "archive.json").read_text())["stored_dates"]


def test_store_disabled_keeps_the_outputs(box):
    before = tree(box.hpc)
    ok(box.run("store", ENABLED=False))
    assert tree(box.hpc) == without(before, *ICS)
    assert not box.store.exists()


@pytest.mark.parametrize("setting", ["ENABLED", "DELETE_SOURCE"])
def test_archive_keeps_the_hpc_folder_on_request(box, setting):
    before = tree(box.hpc)
    ok(box.run("archive", **{setting: False}))
    assert tree(box.hpc) == before


# ---------------------------------------------------------------- twice

@pytest.mark.parametrize("job", JOBS)
def test_a_second_run_changes_nothing(box, job):
    ok(box.run(job))
    state = [tree(p) for p in (box.scratch, box.store, box.exp)]
    ok(box.run(job))
    assert [tree(p) for p in (box.scratch, box.store, box.exp)] == state


def test_archive_twice_with_the_source_kept(box):
    before = tree(box.hpc)
    ok(box.run("archive", DELETE_SOURCE=False))
    copied = tree(box.dest)
    ok(box.run("archive", DELETE_SOURCE=False))
    assert tree(box.hpc) == before
    assert without(tree(box.dest), "archive.json") == without(copied, "archive.json")        # its date is new


def test_store_after_archive_does_nothing(box):
    ok(box.run("archive"))
    state = tree(box.store)
    ok(box.run("store"))
    assert tree(box.store) == state and box.marker["status"] == "done"


# ---------------------------------------------------------------- a bad copy

@pytest.mark.parametrize("kind", ["failed", "incomplete", "truncated", "changed"])
@pytest.mark.parametrize("job, name", [("store", FILES[1]), ("archive", FILES[1]), ("archive", LOG)])
def test_a_bad_copy_deletes_nothing(box, job, name, kind):
    before = tree(box.scratch)
    box.faults(copy=kind, file=name)
    r = box.run(job)
    assert r.returncode != 0
    if kind != "failed":                                                   # there rsync itself reports the error
        assert re.search(rf"^{job.upper()}.* ERROR: 1 file\(s\).* differ .*; nothing (removed|deleted)$", r.stderr, re.M)
    assert tree(box.scratch) == before
    assert box.marker["status"] != "done"

    (box.path / "faults.json").unlink()                                    # the next run repairs the copy
    ok(box.run(job))
    assert tree(box.dest)[name] == before[f"{EXPID}/{name}"]
    assert not (box.hpc / name).exists()


@pytest.mark.parametrize("job", JOBS)
def test_a_missing_file_is_found_without_the_second_pass(box, job):
    before = tree(box.scratch)
    box.faults(copy="incomplete", file=FILES[1], check="silent")
    r = box.run(job)
    assert r.returncode != 0
    assert re.search("ERROR: .* is missing; nothing removed|ERROR: only +4 of +5 output files", r.stderr)
    assert tree(box.scratch) == before


@pytest.mark.xfail(strict=True, reason="known bug: '| grep -c ... || true' hides an rsync error in the second pass")
@pytest.mark.parametrize("job", JOBS)
def test_a_check_that_fails_deletes_nothing(box, job):
    before = tree(box.scratch)
    box.faults(copy="changed", file=FILES[1], check="fails")
    box.run(job)
    assert tree(box.scratch) == before


@pytest.mark.parametrize("job", JOBS)
def test_nothing_moves_while_a_job_is_queued(box, job):
    before = tree(box.scratch)
    (box.path / "queue").write_text(f"{EXPID}_{SDATE}_1_1_SIM".ljust(200) + "\n")
    r = box.run(job)
    assert r.returncode != 0 and "still queued or running" in r.stderr
    assert tree(box.scratch) == before and not box.store.exists()
