"""sim_ms-aurora.py from its configuration to its output files, with a stand-in for the model (tests/standins)."""
import pickle
from datetime import datetime

import numpy as np
import pytest

import standins
from standins import aurora, step_times, truth_array

T0 = np.datetime64("2020-01-01T06:00:00", "ns")          # the second time of the initial conditions
LATITUDES, LONGITUDES = np.arange(90, -90.1, -7.5), np.arange(0, 360, 7.5)
MODEL_GRID = (LATITUDES[:-1], LONGITUDES)                 # Aurora predicts no row at the south pole
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
# Aurora name -> AIUQ-st name of the surface inputs
SURFACE = {"2t": "t2m", "10u": "u10", "10v": "v10", "msl": "msl", "2d": "d2m", "tcwv": "tcwv", "tcc": "tcc",
           "100u": "u100", "100v": "v100", "sp": "sp", "lcc": "lcc", "mcc": "mcc", "hcc": "hcc", "skt": "skt",
           "swvl1": "swvl1", "ci": "ci", "scaled_sd": "sd"}
STATIC = {"z": "orog", "lsm": "lsm", "slt": "slt"}


@pytest.fixture(scope="module", params=["north_to_south", "south_to_north"])
def ics(request, tmp_path_factory):
    return standins.write_initial_conditions(tmp_path_factory.mktemp("ics") / "20200101",
                                             ascending=request.param == "south_to_north")


@pytest.fixture
def make_job(tmp_path, ics, monkeypatch):
    def make(checkpoint):
        job = standins.Job(tmp_path, "ms-aurora", checkpoint, ics, monkeypatch)
        job.checkpoint_path.parent.mkdir(parents=True)
        job.checkpoint_path.write_bytes(b"")
        (job.support / "static").mkdir()
        static = {name: truth_array(source, LATITUDES, LONGITUDES) + 1 for name, source in STATIC.items()}
        (job.support / "static" / "aurora-0.25-v1.5-static.pickle").write_bytes(pickle.dumps(static))
        return job
    return make


def check_batch(batch, surface):
    """The model received the right fields, from north to south, at T-6h and T."""
    times = [T0 - 6 * standins.HOUR, T0]
    np.testing.assert_array_equal(batch.metadata.lat, LATITUDES)
    np.testing.assert_array_equal(batch.metadata.lon, LONGITUDES)
    assert batch.metadata.time == (datetime(2020, 1, 1, 6),) and list(batch.metadata.atmos_levels) == LEVELS
    for name in surface:
        expected = truth_array(SURFACE[name], LATITUDES, LONGITUDES, times)
        np.testing.assert_allclose(batch.surf_vars[name][0], expected, atol=standins.ATOL, err_msg=name)
    for name in aurora.ATMOSPHERE:
        expected = truth_array(name, LATITUDES, LONGITUDES, times, LEVELS)
        np.testing.assert_allclose(batch.atmos_vars[name][0], expected, atol=standins.ATOL, err_msg=name)


def check(ds, name, last, levels=None, offset=0.0):
    standins.assert_output(ds, name, step_times(6, last, T0), T0, *MODEL_GRID, levels=levels, offset=offset)


def test_aurora_1_0(make_job, monkeypatch):
    model, job = aurora.install(monkeypatch), make_job("aurora-0.25-finetuned.ckpt")
    job.run("sim_ms-aurora.py", job.config(out_vars=["t2m", "u10", "v10", "z", "u", "v"]))
    for name in ("t2m", "u10", "v10"):
        check(job.output(name), name, 48)
    for name in ("z", "u", "v"):
        check(job.output(name), name, 48, levels=[850, 500])
    assert type(model.model).__name__ == "Aurora" and model.model.use_lora
    assert model.checkpoint == str(job.checkpoint_path)
    check_batch(model.batch, aurora.SURFACE_V1)
    for name, source in STATIC.items():                   # from the initial conditions: no pickle for 1.0
        np.testing.assert_allclose(model.batch.static_vars[name], truth_array(source, LATITUDES, LONGITUDES),
                                   atol=standins.ATOL)


def test_aurora_1_5(make_job, monkeypatch):
    model, job = aurora.install(monkeypatch), make_job("aurora-0.25-v1.5.ckpt")
    job.run("sim_ms-aurora.py", job.config(end="2020-01-01", out_vars=["u100", "v100", "stl1", "avg_tprate"]))
    for name in ("u100", "v100"):
        check(job.output(name), name, 24)
    # An output-only field (the lead time, 6 to 24) in the units of the standard: m per hour -> kg m-2 s-1.
    rate = job.output("avg_tprate").avg_tprate
    np.testing.assert_allclose(rate[:, 0, 0], np.array([6, 12, 18, 24]) / 3.6, rtol=1e-6)
    assert type(model.model).__name__ == "AuroraV1p5" and model.seed is None
    check_batch(model.batch, SURFACE)
    layer = truth_array("sot", LATITUDES, LONGITUDES, [T0 - 6 * standins.HOUR, T0], [10])[:, 0]     # first layer
    np.testing.assert_allclose(model.batch.surf_vars["stl1"][0], layer, atol=standins.ATOL)
    np.testing.assert_allclose(job.output("stl1").stl1[-1], layer[1][-2::-1] + 24, atol=standins.ATOL)
    np.testing.assert_array_equal(model.batch.surf_vars["insolation"][0, :, 0, 0], [0, 6])          # hours of the day
    for name, source in STATIC.items():                   # from the pickle, not from the initial conditions
        np.testing.assert_allclose(model.batch.static_vars[name], truth_array(source, LATITUDES, LONGITUDES) + 1,
                                   atol=standins.ATOL)


def test_the_member_seeds_the_ensemble(make_job, monkeypatch):
    job = make_job("aurora-0.25-v1.5-ensemble.ckpt")
    for member in (1, 4):
        model = aurora.install(monkeypatch)
        job.run("sim_ms-aurora.py", job.config(end="2020-01-01", member=member, out_vars=["t2m"]))
        assert type(model.model).__name__ == "AuroraV1p5Ensemble" and model.seed == member
        ds = job.output("t2m", member)
        check(ds, "t2m", 24, offset=aurora.SEED_OFFSET * member)
        assert ds.number == member


def test_daily_means_on_a_regular_grid(make_job, monkeypatch):
    aurora.install(monkeypatch)
    job = make_job("aurora-0.25-pretrained.ckpt")
    job.run("sim_ms-aurora.py", job.config(out_vars=["v"], freq="daily", resolution="2", levels="[850, 775]"))
    ds = job.output("v").sel(valid_time=["2020-01-02"])     # the day with its four steps; 775 hPa is interpolated
    latitude = np.arange(-90, 91, 2.0)
    expected = truth_array("v", latitude.clip(-82.5, 90), np.arange(0, 360, 2.0),
                           [np.datetime64("2020-01-02T09")], [850, 775])
    np.testing.assert_array_equal(ds.latitude, latitude)
    np.testing.assert_array_equal(ds.level, [850, 775])
    np.testing.assert_allclose(ds.v, expected, atol=standins.ATOL)
