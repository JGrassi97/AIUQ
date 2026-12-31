"""sim_neuralgcm.py from its configuration to its output files, with a stand-in for the model (tests/standins)."""
import pickle

import numpy as np
import pytest
import xarray as xr

import standins
from standins import START, neuralgcm, read_output, step_times, truth_array

GRID = (neuralgcm.LATITUDES, neuralgcm.LONGITUDES)
MODEL_NAMES = {"z": "geopotential", "t": "temperature", "u": "u_component_of_wind", "v": "v_component_of_wind",
               "q": "specific_humidity", "clwc": "specific_cloud_liquid_water_content",
               "ciwc": "specific_cloud_ice_water_content"}
WARMER = 50.0                                    # AMIP forcing minus the fields of the initial conditions


@pytest.fixture(scope="module")
def ics(tmp_path_factory):
    return standins.write_initial_conditions(tmp_path_factory.mktemp("ics") / "20200101")


@pytest.fixture
def make_job(tmp_path, ics, monkeypatch):
    def make(name="run", checkpoint="stochastic_precip_2_8_deg.pkl"):
        job = standins.Job(tmp_path / name, "neuralgcm", checkpoint, ics, monkeypatch)
        job.checkpoint_path.parent.mkdir(parents=True)
        job.checkpoint_path.write_bytes(pickle.dumps({"name": checkpoint}))
        return job
    return make


def write_amip_forcing(job):
    """SST and sea ice every 6 hours, one file per day, longitudes from 180 W."""
    folder = job.support / "amip-forcings" / "test"
    folder.mkdir(parents=True)
    latitude, longitude = np.arange(-90, 90.1, 7.5), np.arange(0, 360, 7.5)
    for day in range(4):
        times = step_times(24 * day, 24 * day + 18)
        ds = xr.Dataset({name: (("time", "latitude", "longitude"),
                                truth_array(name, latitude, longitude, times) + WARMER) for name in ("sst", "ci")},
                        coords={"time": times, "latitude": latitude, "longitude": longitude})
        ds = ds.assign_coords(longitude=(ds.longitude + 180) % 360 - 180).sortby("longitude")
        ds.to_netcdf(folder / f"forcing-{day}.nc")


def check(ds, name, valid_times, member, **options):
    standins.assert_output(ds, name, valid_times, START, *GRID, levels=[850, 500],
                           offset=neuralgcm.SEED_OFFSET * member, **options)


def hours(times):
    return (np.asarray(times) - np.datetime64("1970-01-01", "ns")) / standins.HOUR


DAYS = START + np.arange(3) * np.timedelta64(1, "D")
DAILY_TOTALS = [24, 24, 18]                      # 1 per hour; the period 18-24 UTC of the last day is not run


def check_daily(ds, name, member):
    """Daily values of a run of three days."""
    np.testing.assert_array_equal(ds.valid_time, DAYS)
    if name == "tp":
        expected = np.broadcast_to(np.array(DAILY_TOTALS)[:, None, None], ds.tp.shape)
    else:                                        # mean of 00, 06, 12 and 18 UTC: the value at 09 UTC
        expected = truth_array(name, *GRID, DAYS + 9 * standins.HOUR, [850, 500]) + neuralgcm.SEED_OFFSET * member
    np.testing.assert_allclose(ds[name], expected, atol=standins.ATOL)


# Hindcast ===============================================================================================

def test_hindcast_values_belong_to_their_times(make_job, monkeypatch):
    model, job = neuralgcm.install(monkeypatch), make_job()
    # Blocks of 3 steps: the 8 steps of the run do not fill the last one.
    job.run("sim_neuralgcm.py", job.config(member=2, out_vars=["t", "u", "v", "tp"], CHUNK_STEPS=3))
    times = step_times(0, 42)
    for name in ("t", "u", "v"):
        ds = job.output(name, member=2)
        check(ds, name, times, member=2)
        assert ds.number == 2
    # Precipitation: the increments of a running total that grows by 1 per hour.
    tp = job.output("tp", member=2)
    np.testing.assert_array_equal(tp.valid_time, times)
    np.testing.assert_allclose(tp.tp.values, np.broadcast_to(np.r_[0, [6] * 7][:, None, None], tp.tp.shape))
    assert [steps for _, steps in model.unrolls] == [3, 3, 2]


def test_the_model_receives_the_initial_conditions_on_its_grid(make_job, monkeypatch):
    model, job = neuralgcm.install(monkeypatch), make_job()
    job.run("sim_neuralgcm.py", job.config(end="2020-01-01"))
    assert model.checkpoint == {"name": job.checkpoint}
    assert model.inputs["sim_time"] == hours(START)
    for name, model_name in MODEL_NAMES.items():
        expected = truth_array(name, *GRID, times=[START], levels=neuralgcm.LEVELS)[0]
        np.testing.assert_allclose(model.inputs[model_name], expected.swapaxes(-1, -2), atol=standins.ATOL)
    # The hindcast keeps the forcings of the start; SST is filled over land.
    sea = ~standins.is_land(*np.meshgrid(*GRID, indexing="ij")).T
    for _, used in model.used_forcings:
        ice, sst = used["sea_ice_cover"], used["sea_surface_temperature"]
        np.testing.assert_allclose(ice, truth_array("ci", *GRID, times=[START])[0].T, atol=standins.ATOL)
        np.testing.assert_allclose(sst[sea], truth_array("sst", *GRID, times=[START])[0].T[sea], atol=standins.ATOL)
        assert np.isfinite(sst).all()


def test_the_member_is_the_seed(make_job, monkeypatch):
    job = make_job()
    for member in (1, 7):
        model = neuralgcm.install(monkeypatch)
        job.run("sim_neuralgcm.py", job.config(end="2020-01-01", member=member))
        assert model.seeds == [member]
        check(job.output("t", member), "t", step_times(0, 18), member)


def test_hindcast_daily_means_on_a_regular_grid(make_job, monkeypatch):
    neuralgcm.install(monkeypatch)
    job = make_job()
    job.run("sim_neuralgcm.py", job.config(out_vars=["u"], freq="daily", resolution="2"))
    ds = job.output("u")
    np.testing.assert_array_equal(ds.valid_time, START + np.array([0, 1]) * np.timedelta64(1, "D"))
    latitude = np.arange(-90, 91, 2.0)
    np.testing.assert_array_equal(ds.latitude, latitude)
    np.testing.assert_array_equal(ds.longitude, np.arange(0, 360, 2.0))
    # Mean of 00, 06, 12 and 18 UTC: the value at 09 UTC. Beyond the outermost rows of the model: their value.
    expected = truth_array("u", latitude.clip(-75, 75), ds.longitude, ds.valid_time + 9 * standins.HOUR, [850, 500])
    np.testing.assert_allclose(ds.u, expected + neuralgcm.SEED_OFFSET, atol=standins.ATOL)


def test_hindcast_daily_totals_start_with_the_run(make_job, monkeypatch):
    neuralgcm.install(monkeypatch)
    job = make_job()
    job.run("sim_neuralgcm.py", job.config(end="2020-01-03", out_vars=["t", "tp"], freq="daily", CHUNK_STEPS=5))
    for name in ("t", "tp"):
        assert [path.name for path in job.files(name)] == [f"out-2020-01-01-2020-01-03-1-{name}.nc"]
        check_daily(job.output(name), name, member=1)


# AMIP ===================================================================================================

def amip_config(job, **options):
    return job.config(end="2020-01-03", run_type="amip", out_vars=["t", "v", "tp"], CHUNK_STEPS=4, **options)


def check_amip_outputs(job, member):
    """Three chunks of one day, one file each, that follow on from one another."""
    for name in ("t", "v", "tp"):
        files = job.files(name, member)
        assert [path.name for path in files] == [
            f"out-2020-01-0{day}-2020-01-0{day}-{member}-{name}.nc" for day in (1, 2, 3)]
        for day, path in enumerate(files):
            times = step_times(24 * day, 24 * day + 18)
            ds = read_output(path)
            if name != "tp":
                check(ds, name, times, member)
                continue
            np.testing.assert_array_equal(ds.valid_time, times)
            increments = [0 if day == 0 else 6, 6, 6, 6]     # also across the chunks
            np.testing.assert_allclose(ds.tp, np.broadcast_to(np.array(increments)[:, None, None], ds.tp.shape))


def check_amip_forcing(model, times):
    """Every step used the AMIP fields of its own time."""
    np.testing.assert_array_equal([hour for hour, _ in model.used_forcings], hours(times))
    sea = ~standins.is_land(*np.meshgrid(*GRID, indexing="ij")).T
    for time, (_, used) in zip(times, model.used_forcings):
        for name, model_name in (("sst", "sea_surface_temperature"), ("ci", "sea_ice_cover")):
            expected = truth_array(name, *GRID, times=[time])[0].T + WARMER
            np.testing.assert_allclose(used[model_name][sea], expected[sea], atol=standins.ATOL)


def test_amip_chunks_follow_on(make_job, monkeypatch):
    model, job = neuralgcm.install(monkeypatch), make_job()
    write_amip_forcing(job)
    job.run("sim_neuralgcm.py", amip_config(job, member=3))
    assert model.seeds == [3]
    assert model.unrolls == [(hours(START) + 24 * day, 4) for day in range(3)]
    check_amip_outputs(job, member=3)
    check_amip_forcing(model, step_times(0, 66))
    assert not list(job.outputs.glob("checkpoints/*/*.pkl"))


def test_amip_resumes_from_its_checkpoint(make_job, monkeypatch):
    job = make_job()
    write_amip_forcing(job)
    neuralgcm.install(monkeypatch, fail_at_unroll=1)
    with pytest.raises(neuralgcm.Interrupted):
        job.run("sim_neuralgcm.py", amip_config(job, member=3))
    first = job.files("t", member=3)
    assert len(first) == 1 and len(list(job.outputs.glob("checkpoints/3/*.pkl"))) == 1
    written = first[0].stat().st_mtime_ns

    model = neuralgcm.install(monkeypatch)
    job.run("sim_neuralgcm.py", amip_config(job, member=3))
    assert model.unrolls == [(hours(START) + 24 * day, 4) for day in (1, 2)]       # not from the start
    assert first[0].stat().st_mtime_ns == written
    check_amip_outputs(job, member=3)
    check_amip_forcing(model, step_times(24, 66))
    assert not list(job.outputs.glob("checkpoints/3/*.pkl"))


# AMIP, daily output =====================================================================================

def daily_config(job, chunk_steps, out_vars=("t", "tp")):
    return job.config(end="2020-01-03", member=3, run_type="amip", out_vars=out_vars, freq="daily",
                      CHUNK_STEPS=chunk_steps)


def check_daily_files(job, names=("t", "tp")):
    """The files of a variable hold every day of the run once, and are named after their days."""
    for name in names:
        parts = [read_output(path) for path in job.files(name, member=3)]
        for path, ds in zip(job.files(name, member=3), parts):
            first, last = (str(ds.valid_time.values[i])[:10] for i in (0, -1))
            assert path.name == f"out-{first}-{last}-3-{name}.nc"
        check_daily(xr.concat(parts, dim="valid_time", data_vars="minimal"), name, member=3)


# 12 steps: a single chunk. 4: whole days. The others end within a day, 1 and 3 also without finishing one.
@pytest.mark.parametrize("chunk_steps", [12, 4, 5, 3, 1])
def test_amip_daily_values_do_not_depend_on_the_chunks(make_job, monkeypatch, chunk_steps):
    model, job = neuralgcm.install(monkeypatch), make_job()
    write_amip_forcing(job)
    job.run("sim_neuralgcm.py", daily_config(job, chunk_steps))
    assert len(model.unrolls) == -(-12 // chunk_steps)
    check_daily_files(job)


@pytest.mark.parametrize("chunk_steps, fail_at", [(4, 1), (4, 2), (5, 1), (3, 2)])
def test_amip_daily_output_resumes_from_its_checkpoint(make_job, monkeypatch, chunk_steps, fail_at):
    job = make_job()
    write_amip_forcing(job)
    neuralgcm.install(monkeypatch, fail_at_unroll=fail_at)
    with pytest.raises(neuralgcm.Interrupted):
        job.run("sim_neuralgcm.py", daily_config(job, chunk_steps))
    written = {path: path.stat().st_mtime_ns for name in ("t", "tp") for path in job.files(name, member=3)}

    model = neuralgcm.install(monkeypatch)
    job.run("sim_neuralgcm.py", daily_config(job, chunk_steps))
    assert model.unrolls[0][0] == hours(START) + 6 * chunk_steps * fail_at          # not from the start
    assert written == {path: path.stat().st_mtime_ns for path in written}
    check_daily_files(job)


def interrupt_with_old_checkpoint(job, monkeypatch, config):
    """Stop a run after its first chunk and leave the checkpoint that AIUQ wrote before issue #67."""
    write_amip_forcing(job)
    neuralgcm.install(monkeypatch, fail_at_unroll=1)
    with pytest.raises(neuralgcm.Interrupted):
        job.run("sim_neuralgcm.py", config)
    (path,) = job.outputs.glob("checkpoints/3/*.pkl")
    content = pickle.loads(path.read_bytes())
    path.write_bytes(pickle.dumps({key: content[key] for key in ("state", "step_done", "last_total")}))
    return path


@pytest.mark.parametrize("chunk_steps, wrong", [(4, r"\['tp'\]"), (6, r"\['t', 'tp'\]")])
def test_old_checkpoint_within_a_day_is_refused(make_job, monkeypatch, chunk_steps, wrong):
    job = make_job()
    checkpoint = interrupt_with_old_checkpoint(job, monkeypatch, daily_config(job, chunk_steps))
    before = checkpoint.read_bytes(), job.files("t", member=3), job.files("tp", member=3)
    model = neuralgcm.install(monkeypatch)
    with pytest.raises(RuntimeError, match=f"daily values of {wrong} would be wrong"):
        job.run("sim_neuralgcm.py", daily_config(job, chunk_steps))
    assert not model.unrolls
    assert before == (checkpoint.read_bytes(), job.files("t", member=3), job.files("tp", member=3))


def test_old_checkpoint_between_days_resumes(make_job, monkeypatch):
    # Daily means of whole-day chunks, and 6-hourly output: nothing is missing in the checkpoint.
    job = make_job("daily")
    interrupt_with_old_checkpoint(job, monkeypatch, daily_config(job, 4, out_vars=["t"]))
    model = neuralgcm.install(monkeypatch)
    job.run("sim_neuralgcm.py", daily_config(job, 4, out_vars=["t"]))
    assert len(model.unrolls) == 2
    check_daily_files(job, names=["t"])

    job = make_job("6-hourly")
    interrupt_with_old_checkpoint(job, monkeypatch, amip_config(job, member=3))
    model = neuralgcm.install(monkeypatch)
    job.run("sim_neuralgcm.py", amip_config(job, member=3))
    assert len(model.unrolls) == 2
    check_amip_outputs(job, member=3)
