"""Site settings of the jobs: modules (SITE in conf/jobs/<PLATFORM.NAME>/site.yml), container command, site template.

The job templates run here with stand-ins for ``module``, ``singularity``, ``apptainer``, ``cdo`` and ``sbatch`` that
write their arguments to a log. ``render`` replaces the placeholders as Autosubmit 4.1.17 does: a setting that is not
there becomes an empty text, a key without a value ``None`` and a list its Python text. The job header of that version
sets ``-xuve -o pipefail``.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "conf/site-template"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

MODELS = sorted(yaml.safe_load(p.read_text())["model"] for p in (ROOT / "conf/cards/models").glob("*_card.yml"))
ICS = sorted(p.name[:-len("_card.yml")] for p in (ROOT / "conf/cards/ics").glob("*_card.yml")
             if p.name not in ("climatology_card.yml", "static_card.yml"))          # fallbacks, not IC sources
SINGULARITY = ["module load singularity"]
CDO = ["module load EB/apps EB/install CDO/2.2.2-gompi-2023b"]
# Job template -> model that runs it.
CONTAINER_JOBS = {"warmup_regrid": "aifs", "prepare_ics": "neuralgcm", "ics_aifs": "aifs", "sim_aifs": "aifs",
                  "postprocess_aifs": "aifs", "sim_neuralgcm": "neuralgcm", "sim_ms-aurora": "ms-aurora",
                  "sim_weathernext": "weathernext"}


# ---------------------------------------------------------------- Autosubmit and HPC stand-ins

def merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def settings(main):
    """The configuration Autosubmit builds: the files of conf/bootstrap/include.yml, in order, then main.yml."""
    names = {"PROJDIR": str(ROOT), "PLATFORM.NAME": main["PLATFORM"]["NAME"], "MODEL.NAME": main["MODEL"]["NAME"],
             "MODEL.ICS": main["MODEL"]["ICS"]}
    data = {}
    for path in yaml.safe_load((ROOT / "conf/bootstrap/include.yml").read_text())["DEFAULT"]["CUSTOM_CONFIG"]["PRE"]:
        path = Path(re.sub("%([A-Z.]+)%", lambda m: names[m.group(1)], path))
        if path.exists():                                                  # Autosubmit warns and goes on
            data = merge(data, yaml.safe_load(path.read_text()))
    return merge(data, main)


def render(text, data):
    def value(m):
        node = data
        for key in m.group(1).split("."):
            if not isinstance(node, dict) or key not in node:
                return ""
            node = node[key]
        return re.sub("%([A-Z0-9_.]+)%", value, str(node))
    return re.sub("%([A-Z0-9_.]+)%", value, text)


@pytest.fixture()
def hpc(tmp_path):
    """run(command, ...) with a PATH that has basic tools and the stand-ins only, whatever this machine installs."""
    bin_dir, log = tmp_path / "bin", tmp_path / "calls.log"
    bin_dir.mkdir()
    for tool in ("bash", "sh", "sed", "tr", "dirname", "uname", "mkdir", "rm", "cat"):
        (bin_dir / tool).symlink_to(shutil.which(tool))

    def stand_in(name, code=0, output=""):
        path = bin_dir / name
        path.write_text(f'#!{BASH}\necho "{name} $*" >> "{log}"\n{output}\nexit {code}\n')
        path.chmod(0o755)

    def run(command):
        log.write_text("")
        r = subprocess.run([BASH, *command], env={"PATH": str(bin_dir), "HOME": str(tmp_path)}, cwd=tmp_path,
                           capture_output=True, text=True, timeout=60)
        r.calls = log.read_text().splitlines()
        return r
    run.stand_in, run.root = stand_in, tmp_path
    return run


def run_job(hpc, template, platform="FELIPE", ics="era5", site=None):
    root = hpc.root / "a000"
    main = {"MODEL": {"NAME": CONTAINER_JOBS[template], "CHECKPOINT_NAME": "aifs-single-mse-1.1.ckpt", "ICS": ics},
            "PLATFORM": {"NAME": platform}, "HPCROOTDIR": str(root), "DEFAULT": {"EXPID": "a000"},
            "JOBNAME": f"a000_{template}", "SDATE": "20100101", "MEMBER": "1",
            "CHUNK_START_DATE": "20100101", "CHUNK_END_DATE": "20100103",
            "EXPERIMENT": {"OUT_VARS": ["t"], "OUT_RES": "1"}, "IC_CHECK": {"STORE": str(hpc.root)},
            "PATHS": {"SUPPORT_FOLDER": "/support", "SIF_FOLDER": "%PATHS.SUPPORT_FOLDER%/sif"}}
    if site is not None:
        main["SITE"] = site
    shutil.copytree(ROOT / "lib", root / "lib")
    sim_output = root / "outputs/t/1/out-2010-01-01-2010-01-03-1-t_temp.nc"           # what POSTPROCESS works on
    sim_output.parent.mkdir(parents=True)
    sim_output.touch()
    hpc.stand_in("cdo")
    script = hpc.root / "job.cmd"
    script.write_text("set -xuve -o pipefail\n"
                      + render((ROOT / f"templates/{template}.sh").read_text(), settings(main)))
    return hpc([str(script)])


def modules(result):
    return [c for c in result.calls if c.startswith("module ")]


# ---------------------------------------------------------------- modules

def test_every_template_that_runs_a_container_is_covered():
    using = {p.stem for p in (ROOT / "templates").glob("*.sh")
             if re.search("container_exec|load_modules|prepare_ics_", p.read_text())}
    assert using == set(CONTAINER_JOBS)


def test_templates_name_no_platform_module_or_container_command():
    for path in [*(ROOT / "templates").glob("*.sh"), *(ROOT / "lib").glob("*.sh")]:
        code = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
        assert not re.search("MARENOSTRUM|FELIPE|PLATFORM_NAME", code, re.I), path
        assert not re.search(r"\b(singularity|apptainer) exec|^\s*ml\b", code, re.M), path
        if path.parent.name == "templates":
            assert not re.search(r"\bmodule load\b", code), path


@pytest.mark.parametrize("template", CONTAINER_JOBS)
@pytest.mark.parametrize("platform", ["MARENOSTRUM5", "FELIPE"])
def test_modules_of_the_existing_sites(hpc, platform, template):
    hpc.stand_in("module")
    hpc.stand_in("singularity")
    r = run_job(hpc, template, platform)
    assert r.returncode == 0, r.stderr
    expected = [] if platform == "FELIPE" else (CDO if template == "postprocess_aifs" else []) + SINGULARITY
    assert modules(r) == expected
    assert r.calls[:len(expected)] == expected                             # before cdo and the container
    assert r.calls[-1].startswith("singularity exec ")


@pytest.mark.parametrize("site", [{}, {"MODULES": "", "MODULES_CDO": ""}, {"MODULES": None, "MODULES_CDO": None}])
def test_unset_modules_load_nothing(hpc, site):
    hpc.stand_in("singularity")                                            # no "module" command on this host
    r = run_job(hpc, "postprocess_aifs", "A_SITE_WITHOUT_FILES", site=site)
    assert r.returncode == 0, r.stderr
    assert r.calls[-1].startswith("singularity exec ")


def test_modules_written_as_a_list_are_loaded(hpc):
    hpc.stand_in("module")
    hpc.stand_in("singularity")
    assert modules(run_job(hpc, "sim_aifs", site={"MODULES": ["gcc/13", "apptainer/1.3"]})) == [
        "module load gcc/13 apptainer/1.3"]


@pytest.mark.parametrize("with_command", [True, False])
def test_a_module_that_does_not_load_stops_the_job(hpc, with_command):
    if with_command:
        hpc.stand_in("module", code=1)
    hpc.stand_in("singularity")
    r = run_job(hpc, "sim_neuralgcm", "MARENOSTRUM5")
    assert r.returncode != 0
    assert "could not load the modules 'singularity'" in r.stderr
    assert not any(c.startswith("singularity") for c in r.calls)


# ---------------------------------------------------------------- container command

@pytest.mark.parametrize("installed, used", [(["singularity"], "singularity"), (["apptainer"], "apptainer"),
                                             (["singularity", "apptainer"], "singularity")])
@pytest.mark.parametrize("template", CONTAINER_JOBS)
def test_jobs_use_the_container_command_of_the_host(hpc, template, installed, used):
    for name in installed:
        hpc.stand_in(name)
    r = run_job(hpc, template)
    assert r.returncode == 0, r.stderr
    containers = [c for c in r.calls if c.split()[0] in ("singularity", "apptainer")]
    assert len(containers) == 1 and containers[0].startswith(f"{used} exec ")
    assert "/support/sif/image_" in containers[0] and "python3 " in containers[0]


@pytest.mark.parametrize("ics", ICS)
def test_every_ic_source_runs_with_apptainer(hpc, ics):
    hpc.stand_in("apptainer")
    r = run_job(hpc, "prepare_ics", ics=ics)
    assert r.returncode == 0, r.stderr
    assert len(r.calls) == 1 and r.calls[0].startswith("apptainer exec ")


@pytest.mark.parametrize("template", CONTAINER_JOBS)
def test_jobs_stop_without_a_container_command(hpc, template):
    r = run_job(hpc, template)
    assert r.returncode != 0
    assert "neither 'singularity' nor 'apptainer' found" in r.stderr


@pytest.mark.parametrize("template", CONTAINER_JOBS)
def test_a_failure_in_the_container_fails_the_job(hpc, template):
    hpc.stand_in("apptainer", code=3)
    assert run_job(hpc, template).returncode != 0


# ---------------------------------------------------------------- climatology build scripts

BUILD = {"build_climatology": 2, "build_wave_climatology": 4}              # script -> Slurm jobs


def build(hpc, script, *args):
    hpc.stand_in("sbatch", output="echo 1")
    hpc.stand_in("readlink", output='for last; do :; done; echo "$last"')  # -m does not exist on macOS
    r = hpc([str(ROOT / f"runscripts/{script}.sh"), str(hpc.root / "clim/out"), "/support/sif/image_era.sif", *args])
    r.calls = "\n".join(r.calls).split("sbatch ")[1:]                      # one job each (--wrap has several lines)
    return r


@pytest.mark.parametrize("script", BUILD)
@pytest.mark.parametrize("args, partition, tasks", [((), None, None), (("", "3"), None, "3"),
                                                    (("cpu", "3"), "cpu", "3")])
def test_build_scripts_partition(hpc, script, args, partition, tasks):
    hpc.stand_in("singularity")
    r = build(hpc, script, *args)
    assert r.returncode == 0, r.stderr
    assert len(r.calls) == BUILD[script]
    for call in r.calls:
        assert re.findall(r"--partition=(\S+)", call) == ([partition] if partition else [])
        assert not re.search(r"(^| )-p ", call)
    if tasks:
        assert any(f"--array={'1-12%3' if script == 'build_climatology' else '0-2'} " in c for c in r.calls)


@pytest.mark.parametrize("script", BUILD)
@pytest.mark.parametrize("command", ["singularity", "apptainer"])
def test_build_scripts_use_the_container_command_of_the_host(hpc, script, command):
    hpc.stand_in(command)
    r = build(hpc, script)
    assert r.returncode == 0, r.stderr
    assert r.calls and all(f"{command} exec --bind " in call for call in r.calls)


@pytest.mark.parametrize("script", BUILD)
def test_build_scripts_submit_nothing_without_a_container_command(hpc, script):
    r = build(hpc, script)
    assert r.returncode != 0 and r.calls == []
    assert "neither 'singularity' nor 'apptainer' found" in r.stderr


def test_build_scripts_name_no_site():
    for script in BUILD:
        assert not re.search("felipe|marenostrum", (ROOT / f"runscripts/{script}.sh").read_text(), re.I)


# ---------------------------------------------------------------- template of a new site

def template_file(kind, name):
    return yaml.safe_load((TEMPLATE / f"jobs/{kind}/{name}/{name}.yml").read_text())["JOBS"]


def minutes(wallclock):
    hours, mins = str(wallclock).split(":")
    return int(hours) * 60 + int(mins)


def test_site_template_has_every_model_and_ic_source():
    for site in ("FELIPE", "MARENOSTRUM5"):                                # the cards name what the sites run
        assert sorted(p.name for p in (ROOT / f"conf/jobs/{site}/models").iterdir()) == MODELS
        assert sorted(p.name for p in (ROOT / f"conf/jobs/{site}/ics").iterdir()) == ICS
    matrix = yaml.safe_load((ROOT / "docs/support-matrix.yml").read_text())
    assert sorted(m["label"] for m in matrix["models"]) == MODELS and len(matrix["ics"]) == len(ICS)
    for kind, names in (("models", MODELS), ("ics", ICS)):
        assert sorted(p.name for p in (TEMPLATE / "jobs" / kind).iterdir()) == names
        for name in names:
            assert template_file(kind, name)
    assert set(yaml.safe_load((TEMPLATE / "jobs/site.yml").read_text())["SITE"]) == set(
        yaml.safe_load((ROOT / "conf/general.yml").read_text())["SITE"])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ics", ICS)
def test_site_template_jobs_are_complete(model, ics):
    platforms = yaml.safe_load((TEMPLATE / "platforms.yml").read_text())["PLATFORMS"]
    jobs = merge(template_file("models", model), template_file("ics", ics))
    felipe = yaml.safe_load((ROOT / f"conf/jobs/FELIPE/models/{model}/{model}.yml").read_text())["JOBS"]
    assert set(felipe) - {"STORE", "ARCHIVE", "WARMUP_REGRID_ACC"} <= set(jobs)      # output store: optional
    for name, job in jobs.items():
        for file in job["FILE"].split(","):
            assert (ROOT / file).is_file(), file
        platform = platforms[job["PLATFORM"]]
        if "WALLCLOCK" in job:
            assert minutes(job["WALLCLOCK"]) <= minutes(platform["MAX_WALLCLOCK"]), name
        for needed in str(job["DEPENDENCIES"]).split():
            assert re.sub(r"-\d+$", "", needed) in {*jobs, "SYNCHRONIZE"}, f"{name}: {needed}"


def test_site_template_waits_for_the_wave_spectra():
    card = yaml.safe_load((ROOT / "conf/cards/ics/era5_card.yml").read_text())
    wallclock = template_file("ics", "era5")["PREPARE_ICS"]["WALLCLOCK"]
    assert minutes(wallclock) * 60 > 2 * card["auxiliary"]["wave_spectrum"]["timeout_s"]


def test_site_template_names_no_existing_site():
    values = set()
    for name, p in yaml.safe_load((ROOT / "conf/platforms.yml").read_text())["PLATFORMS"].items():
        values |= {name, p["HOST"], p["HOST"].split(".", 1)[1], p["PROJECT"], p.get("QUEUE"), p["SCRATCH_DIR"]}
    values |= {"felipe", "marenostrum", "mn5", "polito", "bsc.es", "fat_felipe", "ehpc"}
    text = "\n".join(p.read_text() for p in sorted(TEMPLATE.rglob("*")) if p.is_file())
    found = [v for v in values if v and re.search(rf"(?<![\w-]){re.escape(v)}(?![\w-])", text, re.I)]
    assert not found
    platforms = yaml.safe_load((TEMPLATE / "platforms.yml").read_text())["PLATFORMS"]
    assert {p["USER"] for p in platforms.values()} == {"%PLATFORM.USER_CODE%"}
    assert all(p["HOST"].endswith("example.org") for p in platforms.values())
    assert len({(p["SCRATCH_DIR"], p["PROJECT"]) for p in platforms.values()}) == 1    # one experiment folder
