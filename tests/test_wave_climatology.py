"""ERA5 ocean-wave climatology for ICs without wave fields (EERIE): calendar, accumulation, lookup and masks."""
from pathlib import Path
import logging
import os
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

pytest.importorskip("scipy")
pytest.importorskip("zarr")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runscripts"))
from AIUQst_lib import wave_climatology as wc  # noqa: E402
from AIUQst_lib.waves import WAVE_PERIOD_BANDS  # noqa: E402

BANDS = list(WAVE_PERIOD_BANDS)


def standard_waves():
    data = yaml.safe_load((ROOT / "conf/AIUQ-st/v100/variables.yml").read_text())["data"]
    return {code: spec for code, spec in data.items() if spec["type"] == "wave"}


# ---------------------------------------------------------------- calendar

def test_calendar_day_uses_the_leap_year_calendar():
    times = np.array(["2021-01-01", "2021-02-28", "2020-02-29", "2021-03-01", "2020-03-01", "2021-12-31",
                      "2020-12-31T06"], dtype="datetime64[ns]")
    assert wc.calendar_day(times).tolist() == [1, 59, 60, 61, 61, 366, 366]


def test_29_february_only_in_leap_years():
    dates = wc.dates_of_calendar_day(60, 6, range(1991, 2021))
    assert [str(d)[:13] for d in dates][:2] == ["1992-02-29T06", "1996-02-29T06"] and len(dates) == 8
    assert len(wc.dates_of_calendar_day(61, 0, range(1991, 2021))) == 30


# ---------------------------------------------------------------- building

def test_accumulator_means_directions_and_band_energy():
    acc = wc.WaveAccumulator()
    nan = np.nan
    # Two points: open sea, and a point with waves in one year only (ice in the other); land is all NaN.
    acc.add(swh=np.array([2.0, nan, nan]), mwp=np.array([8.0, nan, nan]), mwd=np.array([350.0, nan, nan]),
            cdww=np.array([1e-3, 2e-3, nan]),
            partitions=[(np.array([1.0, nan, nan]), np.array([11.0, nan, nan])),      # wind sea, 10-12 s
                        (np.array([2.0, nan, nan]), np.array([15.0, nan, nan]))])     # swell, 14-17 s
    acc.add(swh=np.array([4.0, 1.0, nan]), mwp=np.array([10.0, 6.0, nan]), mwd=np.array([10.0, 90.0, nan]),
            cdww=np.array([3e-3, 2e-3, nan]),
            partitions=[(np.array([3.0, 1.0, nan]), np.array([11.0, 5.0, nan])),
                        (np.array([nan, nan, nan]), np.array([nan, nan, nan]))])
    out = acc.result()
    assert out["swh"].tolist()[:2] == [3.0, 1.0] and np.isnan(out["swh"][2])
    assert out["mwp"][0] == pytest.approx(9.0) and out["cdww"][1] == pytest.approx(2e-3)
    assert min(out["mwd"][0], 360 - out["mwd"][0]) < 1e-3                 # circular: 350 and 10 -> 0, not 180
    assert out["mwd"][1] == pytest.approx(90.0)
    assert out["h1012"][0] == pytest.approx(np.sqrt((1.0 + 9.0) / 2))     # sqrt of the mean energy
    assert out["h1417"][0] == pytest.approx(np.sqrt((4.0 + 0.0) / 2))     # no swell energy in the second year
    assert out["h1012"][1] == 0.0                                          # waves, but none in the band
    assert all(np.isnan(out[b][2]) for b in BANDS) and all(out[k].dtype == np.float32 for k in out)


# ---------------------------------------------------------------- filling

def test_nearest_fill_is_periodic_and_limited():
    values = np.full((3, 12), np.nan, dtype="float32")
    values[1, 0] = 5.0
    filled, reachable = wc.nearest_fill(values, np.isfinite(values), max_distance=2)
    assert filled[1, 11] == 5.0 and filled[1, 2] == 5.0          # across the date line and eastwards
    assert np.isnan(filled[1, 5]) and not reachable[1, 5]         # too far
    empty, none = wc.nearest_fill(np.full((2, 2), np.nan), np.zeros((2, 2), bool))
    assert np.isnan(empty).all() and not none.any()


LAT = np.array([60.0, 30.0, 0.0, -30.0, -60.0])
LON = np.arange(8) * 45.0


def write_climatology(path, hours=(0, 6), complete="true", gap=None):
    """A coarse climatology: wave fields defined on longitudes >= 180 except ``gap`` (lat, lon) points."""
    shape = (366, len(hours), LAT.size, LON.size)
    sea = np.zeros((LAT.size, LON.size), bool)
    sea[:, 4:] = True
    defined = sea.copy()
    for i, j in gap or []:
        defined[i, j] = False
    day = np.arange(1, 367, dtype="float32")[:, None, None, None]
    hour = np.asarray(hours, dtype="float32")[None, :, None, None]
    ds = xr.Dataset(coords={"dayofyear": np.arange(1, 367), "hour": list(hours), "latitude": LAT, "longitude": LON})
    for name in wc.CLIMATOLOGY_VARIABLES:
        base = {"swh": 1.0, "mwp": 8.0, "mwd": 270.0, "cdww": 1e-3}.get(name, 0.5)
        if name == "mwd":
            values = np.broadcast_to(np.float32(270.0), shape)
        else:
            values = base + day / 1000 + hour / 100 + np.zeros(shape, "float32")
        ds[name] = (("dayofyear", "hour", "latitude", "longitude"), np.where(defined, values, np.nan))
    ds["wmb"] = (("latitude", "longitude"), np.where(sea, 4000.0, np.nan).astype("float32"))
    ds.attrs.update(complete=complete, years="1991-2020")
    ds.to_zarr(path, mode="w", zarr_format=2)
    return path


def ic_dataset(times=("2050-03-01T00", "2050-03-01T06")):
    """ICs on the coarse grid: land west of 135 deg, a lake at (0, 45), sea ice at (60, 270) and (60, 315)."""
    times = np.array(times, dtype="datetime64[ns]")
    land = np.zeros((LAT.size, LON.size), bool)
    land[:, :3] = True
    land[2, 1] = False                                     # lake far from the climatology's sea
    sst = np.where(land, np.nan, 290.0)[None].repeat(times.size, 0)
    ci = np.zeros_like(sst)
    ci[:, 0, 6:] = 0.9
    ci[np.isnan(sst)] = np.nan
    return xr.Dataset({"sst": (("time", "latitude", "longitude"), sst),
                       "ci": (("time", "latitude", "longitude"), ci),
                       "lsm": (("latitude", "longitude"), land.astype(float))},
                      coords={"time": times, "latitude": LAT, "longitude": LON})


def test_surface_masks_follow_the_source():
    ocean, open_water = wc.surface_masks(ic_dataset())
    assert ocean.dims == ("time", "latitude", "longitude")
    assert bool(ocean[0, 2, 1]) and not bool(ocean[0, 2, 0])
    assert bool(ocean[0, 0, 6]) and not bool(open_water[0, 0, 6])          # sea ice above 0.3


def test_climatological_waves_on_the_source_surface(tmp_path, monkeypatch):
    monkeypatch.setattr(wc, "FILL_DISTANCE", 1)                          # one cell on the coarse grid
    path = write_climatology(tmp_path / "waves.zarr", gap=[(1, 4)])
    ics = ic_dataset()
    missing = {**standard_waves(), 167: {"short_name": "t2m", "type": "sfc"}}
    out, remaining = wc.add_wave_climatology(ics, missing, str(path), reason="no waves")
    assert remaining == {167: {"short_name": "t2m", "type": "sfc"}}
    swh, h1012, cdww, wmb = (out[n].values for n in ("swh", "h1012", "cdww", "wmb"))
    # Calendar day 61 (1 March) and the hour of each state.
    assert swh[0, 2, 5] == pytest.approx(1.0 + 61 / 1000) and swh[1, 2, 5] == pytest.approx(1.0 + 61 / 1000 + 0.06)
    assert out["mwd"].values[0, 2, 5] == pytest.approx(270.0)
    # Land is NaN; the source's sea at 135 deg, next to the climatology's sea, takes the nearest value ...
    land = ic_dataset()["lsm"].values.astype(bool)
    assert np.isnan(swh[:, land]).all() and np.isnan(wmb[:, land]).all()
    assert swh[0, 2, 3] == pytest.approx(swh[0, 2, 4]) and wmb[0, 2, 3] == 4000.0
    assert h1012[0, 2, 3] == 0.0                                           # ... except the bands: 0
    # ... and so does a gap of the climatology itself; the far lake stays NaN.
    assert swh[0, 1, 4] == pytest.approx(swh[0, 1, 5]) and h1012[0, 1, 4] == 0.0
    assert np.isnan(swh[:, 2, 1]).all() and np.isnan(h1012[:, 2, 1]).all()
    # Sea ice: no waves, but drag coefficient and bathymetry as over open sea (as in ERA5).
    assert np.isnan(swh[:, 0, 6:]).all() and np.isnan(h1012[:, 0, 6:]).all()
    assert np.isfinite(cdww[:, 0, 6:]).all() and np.isfinite(wmb[:, 0, 6:]).all()
    assert out["swh"].dims == ("time", "latitude", "longitude") and out["swh"].dtype == np.float32
    assert out["swh"].attrs["units"] == "m" and out["swh"].attrs["fallback_reason"] == "no waves"
    assert "climatology" in out["swh"].attrs["source"] and out["wmb"].attrs["long_name"] == "Model bathymetry"


def test_other_grids_are_interpolated(tmp_path):
    path = write_climatology(tmp_path / "waves.zarr")
    ics = ic_dataset().isel(latitude=slice(None, None, -1))                 # south to north
    ics = ics.assign_coords(longitude=np.where(LON >= 180, LON - 360, LON)).sortby("longitude")
    out, _ = wc.add_wave_climatology(ics, standard_waves(), str(path))
    assert float(out["swh"].sel(latitude=-60.0, longitude=-45.0)[0]) == pytest.approx(1.061, abs=1e-5)
    assert np.isnan(float(out["swh"].sel(latitude=0.0, longitude=0.0)[0]))


def test_without_a_climatology_the_waves_stay_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        out, remaining = wc.add_wave_climatology(ic_dataset(), standard_waves(), str(tmp_path / "none.zarr"))
    assert remaining == standard_waves() and "swh" not in out and "WAVE_CLIMATOLOGY_DATA" in caplog.text
    same, nothing = wc.add_wave_climatology(ic_dataset(), None, str(tmp_path / "none.zarr"))
    assert nothing is None


def test_incomplete_climatology_or_missing_hour_is_refused(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        wc.add_wave_climatology(ic_dataset(), standard_waves(), str(write_climatology(tmp_path / "a.zarr",
                                                                                      complete="false")))
    with pytest.raises(ValueError, match=r"no UTC hour \[6\]"):
        wc.add_wave_climatology(ic_dataset(), standard_waves(), str(write_climatology(tmp_path / "b.zarr",
                                                                                      hours=(0, 12))))


def test_config_and_build_script_agree():
    config = (ROOT / "templates/config.yml").read_text()
    assert 'WAVE_CLIMATOLOGY_DATA: "%PATHS.SUPPORT_FOLDER%/climatology/AIUQ-wave-climatology.zarr"' in config
    build = (ROOT / "runscripts/build_wave_climatology.py").read_text()
    era5 = yaml.safe_load((ROOT / "conf/cards/ics/era5_card.yml").read_text())
    for height, period in era5["auxiliary"]["wave_partitions"]:            # the same partitions as era5 ICs
        assert f'("{height}", "{period}")' in build
    sys.path.insert(0, str(ROOT / "runscripts"))
    import build_wave_climatology as bwc
    assert bwc.parse_days("1-3,60") == [1, 2, 3, 60]
    assert set(bwc.PACKING) == set(wc.CLIMATOLOGY_VARIABLES)


# ---------------------------------------------------------------- bands from the 2D spectrum

def test_accumulator_takes_bands_from_the_spectrum_and_leaves_them_out_without_any():
    acc = wc.WaveAccumulator()
    bands = {name: np.array([2.0, np.nan]) for name in BANDS}
    acc.add(swh=np.array([3.0, 1.0]), mwp=np.array([8.0, 6.0]), mwd=np.array([0.0, 0.0]), cdww=np.array([1e-3, 1e-3]),
            bands=bands)
    acc.add(swh=np.array([3.0, 1.0]), mwp=np.array([8.0, 6.0]), mwd=np.array([0.0, 0.0]), cdww=np.array([1e-3, 1e-3]),
            bands={name: np.array([4.0, 1.0]) for name in BANDS})
    out = acc.result()
    assert out["h1012"][0] == pytest.approx(np.sqrt((4.0 + 16.0) / 2))
    assert out["h1012"][1] == pytest.approx(1.0)                          # one year only
    bare = wc.WaveAccumulator()
    bare.add(swh=np.array([3.0]), mwp=np.array([8.0]), mwd=np.array([0.0]), cdww=np.array([1e-3]))
    assert not set(BANDS) & set(bare.result())


def test_band_days_between_the_spectrum_days_are_interpolated(tmp_path):
    sys.path.insert(0, str(ROOT / "runscripts"))
    import build_wave_climatology as bwc
    path = str(write_climatology(tmp_path / "c.zarr"))
    ds = xr.open_zarr(path, chunks=None).load()
    for name in BANDS:                                      # H = day/1000 on the sample days, junk elsewhere
        values = np.where(((ds["dayofyear"].values - 1) % 4 == 0)[:, None, None, None],
                          ds["dayofyear"].values[:, None, None, None].astype("float32") * 0.001, 99.0)
        ds[name] = ds[name].copy(data=values * np.ones_like(ds[name].values))
    ds.to_zarr(path, mode="w", zarr_format=2)
    bwc.interpolate_band_days(path, 4)
    out = xr.open_zarr(path, chunks=None)["h1012"].isel(hour=0, latitude=2, longitude=6).values
    assert out[2 - 1] == pytest.approx(np.sqrt(0.75 * 0.001 ** 2 + 0.25 * 0.005 ** 2), abs=1e-6)   # H**2 is linear in the day
    assert out[5 - 1] == pytest.approx(0.005, abs=1e-6)                                            # sample days are kept
    w = 0.5   # day 366: halfway from 365 to day 1 (wraps)
    assert out[366 - 1] == pytest.approx(np.sqrt((1 - w) * 0.365 ** 2 + w * 0.001 ** 2), abs=1e-5)
    assert out[60 - 1] < 1.0                                                                        # no junk survives


def test_spectra_are_fetched_by_month_and_days_without_them_are_skipped(tmp_path, monkeypatch):
    import build_wave_climatology as build

    output = str(tmp_path / "clim.zarr")
    latitude, longitude = np.array([10.0, -10.0]), np.array([0.0, 180.0])
    xr.Dataset(coords={"hour": [0, 6]}, attrs={"first_year": 2001, "last_year": 2002, "band_day_step": 8}
               ).to_zarr(output, zarr_format=2)
    calls = []

    def retrieve(times, target, **kwargs):
        calls.append(list(times))
        Path(target).write_text("")

    def read(path):
        energy = np.ones((30, 3))
        return {t: (energy, np.array([10.0, -10.0, 0.0]), np.array([0.0, 180.0, 90.0]), np.array([True, True, False]))
                for t in calls[-1]}

    monkeypatch.setattr(build, "retrieve_spectrum", retrieve)
    monkeypatch.setattr(build, "read_spectra", read)
    build.fetch_spectra(output, [1, 2, 9, 17], spectrum_workers=1)
    assert [[str(t) for t in c] for c in calls] == [["2001-01-01T00", "2001-01-09T00", "2001-01-17T00"],
                                                    ["2002-01-01T00", "2002-01-09T00", "2002-01-17T00"]]
    build.fetch_spectra(output, [1, 9, 17], spectrum_workers=1)
    assert len(calls) == 2                                      # everything is in the cache
    tmpdir = output + ".spectra"
    bands = build.cached_bands(np.datetime64("2001-01-01T00"), latitude, longitude, tmpdir)
    assert bands["h1012"].shape == (2, 2) and (bands["h1012"] > 0).all()

    built = []
    monkeypatch.setattr(build, "open_arco", lambda store: None)
    monkeypatch.setattr(build, "build_day", lambda arco, day, *a: built.append(day) or ({}, [2, 2]))
    monkeypatch.setattr(build, "write_day", lambda *a: None)
    os.makedirs(build.done_dir(output))
    build.days(output, [2, 9, 25], workers=4)
    assert built == [2, 9]                                      # 25 is a sample day without spectra
