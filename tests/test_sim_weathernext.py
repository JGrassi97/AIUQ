"""sim_weathernext.py from its configuration to its output files, with a stand-in for the model (tests/standins)."""
import shutil

import numpy as np
import pytest
import yaml

import standins
from standins import step_times, truth_array, weathernext

T0 = np.datetime64("2020-01-01T06:00:00", "ns")          # the second time of the initial conditions
LATITUDES, LONGITUDES = np.arange(-90, 91, 15.0), np.arange(0, 360, 15.0)
MODEL_NAMES = {"t2m": "2m_temperature", "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
               "sst": "sea_surface_temperature", "z": "geopotential", "u": "u_component_of_wind",
               "v": "v_component_of_wind"}


@pytest.fixture(scope="module", params=["static_aligned", "static_upside_down"])
def ics(request, tmp_path_factory):
    return standins.write_initial_conditions(tmp_path_factory.mktemp("ics") / "20200101",
                                             flip_static=request.param == "static_upside_down")


@pytest.fixture
def job(tmp_path, ics, monkeypatch):
    """The model card as it is, but for the resolution: every second point of the 7.5 deg test grid."""
    shutil.copytree(standins.ROOT / "conf", tmp_path / "conf")
    card_path = tmp_path / "conf/cards/models/weathernext_card.yml"
    card = yaml.safe_load(card_path.read_text())
    card["checkpoints"]["WeatherNext2_2025"]["resolution"] = 15
    card_path.write_text(yaml.safe_dump(card))
    job = standins.Job(tmp_path, "weathernext", "WeatherNext2_2025", ics, monkeypatch)
    job.checkpoint_path.mkdir(parents=True)
    for seed in (1, 2, 10):                               # numeric order: model10 is the third
        (job.checkpoint_path / f"model{seed}.npz").write_text(str(seed))
    return job


def check(ds, name, member, seed, last, levels=None):
    offset = weathernext.WEIGHTS_OFFSET * seed + weathernext.KEY_OFFSET * member
    standins.assert_output(ds, name, step_times(6, last, T0), T0, LATITUDES, LONGITUDES, levels=levels, offset=offset)


def test_values_belong_to_their_times(job, monkeypatch):
    weathernext.install(monkeypatch)
    job.run("sim_weathernext.py", job.config(out_vars=["t2m", "u10", "v10", "sst", "u", "v", "tp"]))
    for name in ("t2m", "u10", "v10", "sst"):             # sst: undefined over land, as in the input
        check(job.output(name), name, 1, 1, 48)
    for name in ("u", "v"):
        check(job.output(name), name, 1, 1, 48, levels=[850, 500])
    tp = job.output("tp")                                 # an output-only field: the lead time
    np.testing.assert_array_equal(tp.valid_time, step_times(6, 48, T0))
    np.testing.assert_array_equal(tp.tp, np.broadcast_to(np.arange(6, 49, 6)[:, None, None], tp.tp.shape))


def test_the_model_receives_the_initial_conditions_on_its_grid(job, monkeypatch):
    model = weathernext.install(monkeypatch)
    job.run("sim_weathernext.py", job.config(end="2020-01-01", out_vars=["t2m"]))
    assert model.config_name == "weathernext2/configs/WeatherNext2"
    inputs, times = model.inputs, [T0 - 6 * standins.HOUR, T0]
    np.testing.assert_array_equal(inputs.lat, LATITUDES)
    np.testing.assert_array_equal(inputs.lon, LONGITUDES)
    np.testing.assert_array_equal(inputs.time.values / standins.HOUR, [-6, 0])
    for name, model_name in MODEL_NAMES.items():
        levels = weathernext.LEVELS if name in ("z", "u", "v") else None
        assert inputs[model_name].dims == ("batch", "time", *(["level"] if levels else []), "lat", "lon")
        np.testing.assert_allclose(inputs[model_name][0], truth_array(name, LATITUDES, LONGITUDES, times, levels),
                                   atol=standins.ATOL, err_msg=name)
    for name, model_name in (("orog", "geopotential_at_surface"), ("lsm", "land_sea_mask")):
        np.testing.assert_allclose(inputs[model_name], truth_array(name, LATITUDES, LONGITUDES), atol=standins.ATOL)
    # The forcings are those of the valid times: at 0 E the day starts at 00 UTC.
    hours = np.array([12, 18, 24, 30])
    np.testing.assert_array_equal(model.forcings.time.values / standins.HOUR, hours - 6)
    np.testing.assert_allclose(model.forcings.day_progress_cos.sel(lon=0).squeeze(), np.cos(2 * np.pi * hours / 24),
                               atol=1e-6)


def test_the_member_selects_the_weights_and_the_noise(job, monkeypatch):
    for member, seed in ((1, 1), (2, 2), (3, 10), (4, 1)):
        model = weathernext.install(monkeypatch)
        job.run("sim_weathernext.py", job.config(end="2020-01-01", member=member, out_vars=["t2m"]))
        assert model.weights == str(seed)
        assert model.key == (("seed", 0), ("fold_in", member))
        ds = job.output("t2m", member)
        check(ds, "t2m", member, seed, 24)
        assert ds.number == member


def test_daily_means_on_a_regular_grid(job, monkeypatch):
    weathernext.install(monkeypatch)
    job.run("sim_weathernext.py", job.config(out_vars=["v"], freq="daily", resolution="2", levels="[850, 775]"))
    ds = job.output("v").sel(valid_time=["2020-01-02"])     # the day with its four steps; 775 hPa is interpolated
    expected = truth_array("v", np.arange(-90, 91, 2.0), np.arange(0, 360, 2.0), [np.datetime64("2020-01-02T09")],
                           [850, 775])
    np.testing.assert_array_equal(ds.level, [850, 775])
    np.testing.assert_allclose(ds.v, expected + weathernext.WEIGHTS_OFFSET + weathernext.KEY_OFFSET,
                               atol=standins.ATOL)
