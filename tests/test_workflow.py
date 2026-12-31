"""The FELIPE workflow keeps the HPC scratch small: initial conditions at most two start dates ahead, the outputs of
each start date moved to the output store by its STORE job, ARCHIVE last (conf/jobs/FELIPE/models/, templates/).

The job graph these files give was checked with Autosubmit 4.1.17 itself: ``PREPARE_ICS`` of a date depends on every
``SIM`` job (members x chunks) two dates earlier and on nothing for the first two dates, ``STORE`` of a date on every
job of that date, ``ARCHIVE`` on every ``STORE``. (A ``-N`` distance to a section that runs once per date is ignored
by Autosubmit 4.1, which is why the limit points at ``SIM``, and a placeholder is not accepted as the distance.)

MareNostrum 5 is different: no output store (no STORE, no ARCHIVE) and no limit on the start dates ahead. A CLEAN job
removes the initial conditions of each start date after its simulations, and the outputs stay on the HPC.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted(p.name for p in (ROOT / "conf/jobs/FELIPE/models").iterdir() if p.is_dir())
PLACEHOLDER = re.compile(r"%[A-Z0-9_.]+%")

MN5 = ROOT / "conf/jobs/MARENOSTRUM5"
MN5_MODELS = sorted(p.name for p in (MN5 / "models").iterdir() if p.is_dir())
MN5_ICS = sorted(p.name for p in (MN5 / "ics").iterdir() if p.is_dir())
# The chunks of a member run one after the other (SIM-1).
MN5_IN_SEQUENCE = {
    "SYNCHRONIZE": set(),
    "PREPARE_ICS": {"SYNCHRONIZE"},
    "SIM": {"SIM-1", "PREPARE_ICS"},
    "CLEAN": {"SIM"},
}
MN5_DEPENDENCIES = {
    "ms-aurora": MN5_IN_SEQUENCE,
    "neuralgcm": MN5_IN_SEQUENCE,
    "weathernext": MN5_IN_SEQUENCE,
    # The regridding matrices are made first, on both kinds of node. SIM reads the input
    # state of SAVE_ICS and does not wait for the previous chunk; POSTPROCESS regrids its output.
    "aifs": {
        "SYNCHRONIZE": set(),
        "WARMUP_REGRID": {"SYNCHRONIZE"},
        "WARMUP_REGRID_ACC": {"WARMUP_REGRID"},
        "PREPARE_ICS": {"WARMUP_REGRID_ACC"},
        "SAVE_ICS": {"PREPARE_ICS"},
        "SIM": {"SAVE_ICS"},
        "POSTPROCESS": {"SIM"},
        "CLEAN": {"SIM"},
    },
}


def jobs(model):
    return yaml.safe_load((ROOT / f"conf/jobs/FELIPE/models/{model}/{model}.yml").read_text())["JOBS"]


def deps(value):
    return set(value.split()) if isinstance(value, str) else set(value or {})


@pytest.mark.parametrize("model", MODELS)
def test_initial_conditions_at_most_two_dates_ahead(model):
    assert "SIM-2" in deps(jobs(model)["PREPARE_ICS"].get("DEPENDENCIES"))


@pytest.mark.parametrize("model", MODELS)
def test_each_start_date_is_stored_when_its_jobs_are_done(model):
    j = jobs(model)
    store = j["STORE"]
    assert store["FILE"] == "templates/store.sh"
    assert str(store["PLATFORM"]).lower() == "local" and str(store["RUNNING"]).lower() == "date"
    needed = {"SIM"} | ({"POSTPROCESS", "CLEAN"} & set(j))              # every job of the date that writes or cleans
    assert deps(store["DEPENDENCIES"]) == needed
    assert j["ARCHIVE"]["DEPENDENCIES"] == {"STORE": {"DATES_TO": "all"}}


def mn5_jobs(model, ics):
    """The jobs of an experiment, merged in the order of conf/bootstrap/include.yml."""
    merged = {}
    for path in (ROOT / "conf/general.yml", MN5 / f"models/{model}/{model}.yml", MN5 / f"ics/{ics}/{ics}.yml"):
        for name, job in yaml.safe_load(path.read_text())["JOBS"].items():
            merged.setdefault(name, {}).update(job)
    return merged


def test_every_model_of_marenostrum5_has_its_expected_dependencies():
    assert set(MN5_MODELS) == set(MN5_DEPENDENCIES)


@pytest.mark.parametrize("ics", MN5_ICS)
@pytest.mark.parametrize("model", MN5_MODELS)
def test_job_dependencies_on_marenostrum5(model, ics):
    j = mn5_jobs(model, ics)
    assert {name: deps(job.get("DEPENDENCIES")) for name, job in j.items()} == MN5_DEPENDENCIES[model]
    # CLEAN removes the initial conditions that all members and chunks of the date read: one job per date, after them all
    assert j["CLEAN"]["FILE"] == "templates/clean.sh"
    assert {name: j[name]["RUNNING"].upper() for name in ("PREPARE_ICS", "SIM", "CLEAN")} == {
        "PREPARE_ICS": "DATE", "SIM": "CHUNK", "CLEAN": "DATE"}


@pytest.mark.parametrize("name", ["sim_neuralgcm.sh", "sim_ms-aurora.sh", "sim_weathernext.sh", "postprocess_aifs.sh"])
def test_jobs_that_write_outputs_list_them_for_store(name):
    text = (ROOT / "templates" / name).read_text()
    assert "AIUQ_OUTPUT_RECORD=" in text
    assert "store_pending/%SDATE%/${JOBNAME}.txt" in text


@pytest.mark.parametrize("path", ["templates/store.sh", "templates/archive.sh", "lib/output_store.sh"])
def test_store_scripts(path):
    text = (ROOT / path).read_text()
    # Autosubmit replaces %NAME% in templates: any other percent sign would be read as a placeholder.
    assert "%" not in PLACEHOLDER.sub("", text)
    if path.startswith("lib/"):
        assert not PLACEHOLDER.search(text)                                # sourced as is, never rendered
    if shutil.which("bash"):
        subprocess.run(["bash", "-n", str(ROOT / path)], check=True)


@pytest.mark.parametrize("name", ["sim_neuralgcm.sh", "sim_weathernext.sh"])
def test_jax_models_run_with_full_float32_on_the_gpu(name):
    # TF32 (default on recent NVIDIA cards) rounds the inputs of JAX matrix products to a 10-bit mantissa:
    # in NeuralGCM the global-mean geopotential was offset and jumped by about 90 m2 s-2.
    text = (ROOT / "templates" / name).read_text()
    assert "--env NVIDIA_TF32_OVERRIDE=0" in text
