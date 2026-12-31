"""ERA5 climatology of u100, v100, clwc, ciwc: the build, and the month and UTC hour taken by each IC source."""
from pathlib import Path
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

pytest.importorskip("netCDF4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runscripts"))
import build_climatology as build  # noqa: E402
from AIUQst_lib.support_data import add_fallback, select_climatology  # noqa: E402

LEVELS, LAT, LON = [500, 1000], [90., 0., -90.], [0., 90., 180., 270.]
SPECS = {246: ("clwc", "kg kg**-1"), 247: ("ciwc", "kg kg**-1"), 228246: ("u100", "m s**-1"), 228247: ("v100", "m s**-1")}
SPECS = {code: {"short_name": name, "long_name": name, "units": units} for code, (name, units) in SPECS.items()}
CARD = yaml.safe_load((ROOT / "conf/cards/ics/climatology_card.yml").read_text())
CROSSING = ["2001-01-31T18", "2001-02-01T00"]


def value(month, hour):
    return month * 100 + hour


# ------------------------------------------------------------------------------- build

def archive(first="1999-12-01", last="2002-01-01"):
    """6-hourly fields: month * 100 + hour, plus 10 in 2001; v100 has the opposite sign."""
    time = np.arange(np.datetime64(first, "ns"), np.datetime64(last, "ns"), np.timedelta64(6, "h"))
    index = xr.DataArray(time, dims="time").dt
    series = (value(index.month, index.hour) + 10. * (index.year == 2001)).values.astype("float32")
    out = xr.Dataset(coords={"time": time, "level": LEVELS, "latitude": LAT, "longitude": LON})
    for name, (arco_name, *_) in build.VARIABLES.items():
        dims = ("time",) + (("level",) if name in ("clwc", "ciwc") else ()) + ("latitude", "longitude")
        shape = tuple(out.sizes[d] for d in dims)
        field = np.broadcast_to(series.reshape((-1,) + (1,) * (len(dims) - 1)), shape)
        out[arco_name] = (dims, -field if name == "v100" else field.copy())
    return out


@pytest.fixture
def arco(monkeypatch):
    source = archive()
    monkeypatch.setattr(build, "open_arco", lambda store: source)
    monkeypatch.setattr(build.time, "sleep", lambda seconds: None)
    return source


def test_means_by_month_and_hour_with_source_and_period(tmp_path, arco):
    output = tmp_path / "climatology.nc"
    xr.Dataset(attrs={"original": "yes"}).to_netcdf(output)
    build.main(["build", "--output", str(output), "--months", "1-6", "--first-year", "2000", "--last-year", "2001"])
    with pytest.raises(SystemExit, match="24 of 48 parts"):
        build.main(["finalize", "--output", str(output), "--first-year", "2000", "--last-year", "2001"])
    build.main(["build", "--output", str(output), "--months", "7-12", "--first-year", "2000", "--last-year", "2001"])
    build.main(["finalize", "--output", str(output), "--first-year", "2000", "--last-year", "2001"])
    with xr.open_dataset(output) as out:
        assert out.u100.dims == ("month", "hour", "latitude", "longitude")
        assert out.clwc.dims == ("month", "hour", "level", "latitude", "longitude")
        assert out.month.values.tolist() == list(range(1, 13)) and out.hour.values.tolist() == [0, 6, 12, 18]
        for month, days in [(2, (29, 28)), (7, (31, 31))]:                      # 2000 is a leap year
            for hour in (0, 18):
                expected = value(month, hour) + 10 * days[1] / sum(days)
                for name, sign in [("u100", 1), ("v100", -1), ("clwc", 1), ("ciwc", 1)]:
                    np.testing.assert_allclose(out[name].sel(month=month, hour=hour), sign * expected, rtol=1e-6)
                assert out.sample_count.sel(month=month, hour=hour) == sum(days)
        for name in build.VARIABLES:
            assert out[name].dtype == "float32"
            assert out[name].attrs["climatology_period"] == "2000-01-01/2001-12-31"
            assert out[name].attrs["source_store"] == build.ARCO_ERA5
        assert out.attrs["climatology_period"] == "2000-01-01/2001-12-31"
    backup, = tmp_path.glob("*.bak")
    with xr.open_dataset(backup) as original:
        assert original.attrs["original"] == "yes"
    assert sorted(tmp_path.iterdir()) == sorted([output, backup])                # no parts or partial file left


def test_build_resumes_from_the_last_checkpoint(tmp_path, arco, monkeypatch):
    output, read, reads, broken = str(tmp_path / "c.nc"), build.read_field, [], [True]

    def flaky(source, name, when):
        reads.append(when)
        if broken[0] and when >= np.datetime64("2001-03-10"):
            raise OSError("network down")
        return read(source, name, when)

    monkeypatch.setattr(build, "read_field", flaky)
    monkeypatch.setattr(build, "CHECKPOINT_YEARS", 1)
    with pytest.raises(OSError):
        build.build(output, [3], 2000, 2001, workers=2)
    reads.clear()
    broken[0] = False
    build.build(output, [3], 2000, 2001, workers=2)
    first_hour = [t for t in reads if t.astype("datetime64[h]").astype(int) % 24 == 0]
    assert len(first_hour) == 31 * 4 and min(first_hour) >= np.datetime64("2001-03-01")    # 2000 not read again
    with np.load(build.part_path(output, 3, 0)) as part:
        np.testing.assert_allclose(part["u100"], 31 * 300. + 31 * 310.)
    reads.clear()
    build.build(output, [3], 2000, 2001, workers=2)
    assert not reads
    with pytest.raises(ValueError, match="other settings"):
        build.build(output, [3], 1999, 2001, workers=2)


def test_fields_in_transit_are_limited_to_the_workers():
    class Pool:
        waiting = most = 0

        def submit(self, read, arco, name, when):
            Pool.waiting += 1
            Pool.most = max(Pool.most, Pool.waiting)
            return self

        def result(self):
            Pool.waiting -= 1
            return 1.

    sums = {name: np.zeros(1) for name in build.VARIABLES}
    build.add_month(None, sums, build.month_times(2000, 2, 6), Pool(), workers=3)
    assert Pool.most == 3 and Pool.waiting == 0
    assert all(total == 29 for total in sums.values())


def test_incomplete_or_undefined_archive_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "open_arco", lambda store: archive(last="2001-01-31"))
    with pytest.raises(ValueError, match="every day of 2001-01"):
        build.build(str(tmp_path / "a.nc"), [1], 2001, 2001)
    source = archive()
    source["specific_cloud_ice_water_content"][5] = np.nan
    monkeypatch.setattr(build, "open_arco", lambda store: source)
    with pytest.raises(ValueError, match="Non-finite ciwc"):
        build.build(str(tmp_path / "b.nc"), [12], 1999, 1999)


# ------------------------------------------------------------------------------- readers

def climatology_file(path, month=True):
    """Hours stored in reverse order, so that a selection by position gives wrong values."""
    hours, months = np.array([18, 12, 6, 0]), np.arange(1, 13)
    base = value(months[:, None], hours[None, :]) if month else value(0, hours)
    dims = (("month",) if month else ()) + ("hour",)
    ds = xr.Dataset(coords={"hour": hours, "level": LEVELS, "latitude": LAT, "longitude": LON})
    if month:
        ds = ds.assign_coords(month=months)
    for spec in SPECS.values():
        inner = (("level",) if spec["short_name"] in ("clwc", "ciwc") else ()) + ("latitude", "longitude")
        shape = tuple(ds.sizes[d] for d in inner)
        data = np.broadcast_to(base.reshape(base.shape + (1,) * len(inner)), base.shape + shape).astype("float32")
        ds[spec["short_name"]] = (dims + inner, data, {"units": spec["units"], "climatology_period": "1991/2020"})
    ds.to_netcdf(path)
    return str(path)


def target(times):
    return xr.Dataset(coords={"time": np.array(times, dtype="datetime64[ns]"), "level": LEVELS, "latitude": LAT,
                              "longitude": LON})


def assert_fields(out, expected):
    for spec in SPECS.values():
        field = out[spec["short_name"]]
        assert field.sizes["time"] == 2
        for i, number in enumerate(expected):
            np.testing.assert_allclose(field.isel(time=i), number)


@pytest.mark.parametrize("month, times, expected", [
    (True, ["2001-01-15T00", "2001-01-15T06"], [100, 106]),
    (True, ["2001-07-15T00", "2001-07-15T06"], [700, 706]),
    (True, CROSSING, [118, 200]),
    (True, ["2000-12-31T18", "2001-01-01T00"], [1218, 100]),
    (False, CROSSING, [18, 0]),
])
def test_fallback_takes_month_and_hour_of_each_time(tmp_path, month, times, expected):
    path = climatology_file(tmp_path / "c.nc", month)
    out, missing = add_fallback(target(times), SPECS, CARD, path, True, reason="not archived")
    assert missing is None
    assert_fields(out, expected)
    assert out.clwc.dims == ("time", "level", "latitude", "longitude")
    assert not {"month", "hour"} & set(out.coords)
    # The ICs record the period of the climatology they took the field from.
    assert out.clwc.attrs["climatology_period"] == "1991/2020" and out.clwc.attrs["source"] == "ERA5 climatology"


def test_only_the_selected_fields_are_loaded(tmp_path, monkeypatch):
    loaded, load = [], xr.Dataset.load
    monkeypatch.setattr(xr.Dataset, "load", lambda self, **kw: loaded.append(dict(self.sizes)) or load(self, **kw))
    with xr.open_dataset(climatology_file(tmp_path / "c.nc")) as climatology:
        select_climatology(climatology, target(CROSSING).time)
        assert not any(climatology[name].variable._in_memory for name in climatology.data_vars)
    assert loaded == [{"level": 2, "latitude": 3, "longitude": 4}] * 2


def test_climatology_without_hour_is_refused():
    with pytest.raises(ValueError, match="'hour' dimension"):
        select_climatology(xr.Dataset({"u100": ("month", np.ones(12))}, {"month": range(1, 13)}), target(CROSSING).time)


T_SPEC = {130: {"short_name": "t", "long_name": "Temperature", "units": "K"},
          172: {"short_name": "lsm", "long_name": "Land-sea mask", "units": "1"}}
STANDARD = {"variables": {"data": {**T_SPEC, **SPECS}},
            "pressure_levels": {"values": LEVELS, "units": {"valid": "hPa", "aliases": []}}}
SOURCE_CARD = {"variables": {130: {"name": "temperature"}},
               "pressure_levels": {"name": "level", "units": "hPa", "values": LEVELS}}


def run_retrieval(module, monkeypatch, tmp_path, month, **settings):
    """``main`` of a retrieval script: temperature from the source, land-sea mask from the static file."""
    config = {"INI_DATA_PATH": str(tmp_path / "ics" / "out.zarr"), "IC_NAME": "source",
              "CLIMATOLOGY_DATA": climatology_file(tmp_path / "c.nc", month), "STATIC_DATA": str(tmp_path / "static.nc"),
              **settings}
    xr.Dataset({"lsm": (("latitude", "longitude"), np.ones((3, 4)), {"units": "1"})},
               {"latitude": LAT, "longitude": LON}).to_netcdf(config["STATIC_DATA"])
    cards = {"source": SOURCE_CARD, "static": {"variables": {172: {"name": "lsm"}}}, "climatology": CARD}
    monkeypatch.setattr(module, "parse_arguments", lambda: type("Args", (), {"config": None}))
    monkeypatch.setattr(module, "read_config", lambda path: config)
    monkeypatch.setattr(module, "read_ic_card", lambda root, name: cards[name])
    monkeypatch.setattr(module, "read_std_version", lambda root, version: STANDARD)
    module.main()
    return xr.open_zarr(config["INI_DATA_PATH"])


def temperature(times):
    ds = target(times)
    ds["level"].attrs["units"] = "hPa"
    ds["temperature"] = (("time", "level", "latitude", "longitude"),
                         np.full((len(times), 2, 3, 4), 280., "float32"), {"units": "K"})
    return ds


@pytest.mark.parametrize("month, expected", [(True, [118, 200]), (False, [18, 0])])
def test_download_era5_selects_month_and_hour(tmp_path, monkeypatch, month, expected):
    pytest.importorskip("gcsfs")
    pytest.importorskip("zarr")
    pytest.importorskip("scipy")
    import download_era5
    hourly = temperature(np.arange(np.datetime64("2001-01-31T00"), np.datetime64("2001-02-02T00")))
    open_zarr = xr.open_zarr
    monkeypatch.setattr(download_era5.gcsfs, "GCSFileSystem",
                        lambda token: type("Fs", (), {"get_mapper": staticmethod(lambda path: "arco")}))
    monkeypatch.setattr(xr, "open_zarr", lambda store, **kw: hourly if store == "arco" else open_zarr(store, **kw))
    out = run_retrieval(download_era5, monkeypatch, tmp_path, month,
                        START_TIME="2001-01-31T18", END_TIME="2001-02-01T18")
    assert out.time.values.tolist() == target(CROSSING).time.values.tolist()
    assert_fields(out, expected)


@pytest.mark.parametrize("month, expected", [(True, [118, 200]), (False, [18, 0])])
def test_retrieve_eerie_local_selects_month_and_hour(tmp_path, monkeypatch, month, expected):
    pytest.importorskip("ecmwfapi")
    pytest.importorskip("zarr")
    pytest.importorskip("scipy")
    import retrieve_eerie_local
    monkeypatch.setattr(retrieve_eerie_local, "read_model_card", lambda root, name: {})
    folder = tmp_path / "eerie" / "temperature" / "1"
    folder.mkdir(parents=True)
    temperature(CROSSING).assign_coords(step=0).to_netcdf(folder / "temperature_20010131.nc")
    out = run_retrieval(retrieve_eerie_local, monkeypatch, tmp_path, month,
                        START_TIME="2001-01-31", EERIE_PATH=str(tmp_path / "eerie"))
    assert_fields(out, expected)
