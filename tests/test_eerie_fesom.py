"""EERIE IFS-FESOM2-SR ICs (DKRZ km-scale cloud): experiment and member, HTTP back-off, kerchunk metadata and
time axes, GRIB decoding, assembly. Offline: the service is replaced by real GRIB messages on a coarse grid."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

eccodes = pytest.importorskip("eccodes")
numcodecs = pytest.importorskip("numcodecs")
pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runscripts"))
import download_eerie_fesom as ef  # noqa: E402

TIMES = ef.ic_times("2020-01-01")
HOUR = np.timedelta64(1, "h")
FILL = 4611686018427387904                    # fill value of the time arrays of the service
# Variables published by the 0.25 deg collections (read from the service on 2026-12-02).
PUBLISHED = {
    "pl": {"z", "t", "u", "v", "q", "w", "r"},
    "sfc": {"10si", "10u", "10v", "2d", "2sh", "2t", "blh", "ci", "hcc", "i10fg", "lcc", "mcc", "msl", "sd",
            "skt", "sp", "sst", "tcc", "tciw", "tclw", "tcw", "tcwv"},
    "soil": {"vsw", "sot"},
}


def card():
    return yaml.safe_load((ROOT / "conf/cards/ics/eerie-fesom_card.yml").read_text())


def standard():
    return {
        "variables": yaml.safe_load((ROOT / "conf/AIUQ-st/v100/variables.yml").read_text()),
        "pressure_levels": yaml.safe_load((ROOT / "conf/AIUQ-st/v100/pressure_levels.yml").read_text()),
    }


@pytest.fixture
def coarse_grid(monkeypatch):
    """5 x 8 grid (90 to -90 by 45 deg, 0 to 315 by 45 deg) instead of 721 x 1440."""
    monkeypatch.setattr(ef, "NLAT", 5)
    monkeypatch.setattr(ef, "NLON", 8)
    monkeypatch.setattr(ef, "LATITUDES", np.linspace(90.0, -90.0, 5))
    monkeypatch.setattr(ef, "LONGITUDES", np.arange(8) * 45.0)


# ---------------------------------------------------------------- GRIB messages and a fake service

def grib(values, valid=None, level=None, kind="sfc", nlat=5, nlon=8, first_lat=90.0, missing=False):
    """One GRIB2 message on a regular grid, as the service serves it."""
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for key, value in [("Ni", nlon), ("Nj", nlat), ("latitudeOfFirstGridPointInDegrees", first_lat),
                           ("latitudeOfLastGridPointInDegrees", -first_lat),
                           ("longitudeOfFirstGridPointInDegrees", 0.0),
                           ("longitudeOfLastGridPointInDegrees", 360.0 - 360.0 / nlon),
                           ("iDirectionIncrementInDegrees", 360.0 / nlon),
                           ("jDirectionIncrementInDegrees", 180.0 / (nlat - 1)),
                           ("jScansPositively", 0)]:
            eccodes.codes_set(handle, key, value)
        if valid is not None:
            moment = valid.astype("datetime64[m]").item()
            eccodes.codes_set(handle, "dataDate", int(moment.strftime("%Y%m%d")))
            eccodes.codes_set(handle, "dataTime", int(moment.strftime("%H%M")))
        if kind == "pl":
            eccodes.codes_set(handle, "typeOfLevel", "isobaricInhPa")
            eccodes.codes_set(handle, "level", int(level))
        elif kind == "soil":
            eccodes.codes_set(handle, "typeOfLevel", "soilLayer")
            eccodes.codes_set(handle, "level", int(level))
        values = np.asarray(values, dtype="float64").ravel()
        if missing:
            eccodes.codes_set(handle, "bitmapPresent", 1)
            eccodes.codes_set(handle, "missingValue", 9999)
            values = np.where(np.isnan(values), 9999.0, values)
        eccodes.codes_set_values(handle, values)
        return eccodes.codes_get_message(handle)
    finally:
        eccodes.codes_release(handle)


def encoded(array, compressor=None):
    raw = np.ascontiguousarray(array).tobytes()
    return numcodecs.get_codec(compressor).encode(raw) if compressor else raw


class FakeService:
    """{path: bytes} served by .get(); counts requests like ef.Client."""

    def __init__(self):
        self.files, self.requests, self.calls = {}, 0, []

    def get(self, path):
        self.requests += 1
        self.calls.append(path)
        if path not in self.files:
            raise ef.NotAvailable(path)
        return self.files[path]

    def add_dataset(self, dataset, times, levels=None, variables=(), time_chunk=3):
        """Consolidated kerchunk metadata, a zstd time axis padded with the fill value, a level array."""
        seconds = ((times - np.datetime64("1970-01-01T00", "s")) / np.timedelta64(1, "s")).astype("int64")
        n_chunks = -(-seconds.size // time_chunk)
        padded = np.full(n_chunks * time_chunk, FILL, dtype="<i8")
        padded[:seconds.size] = seconds
        zstd = {"id": "zstd", "level": 0}
        meta = {"time/.zarray": {"shape": [seconds.size], "chunks": [time_chunk], "dtype": "<i8",
                                 "compressor": zstd, "filters": None, "fill_value": FILL},
                "time/.zattrs": {"_ARRAY_DIMENSIONS": ["time"], "units": "seconds since 1970-01-01T00:00:00",
                                 "calendar": "proleptic_gregorian"}}
        for i in range(n_chunks):
            self.files[f"{dataset}/kerchunk/time/{i}"] = encoded(padded[i * time_chunk:(i + 1) * time_chunk], zstd)
        dims = ["time", "value"]
        if levels is not None:
            meta["level/.zarray"] = {"shape": [len(levels)], "chunks": [len(levels)], "dtype": "<i8",
                                     "compressor": None, "filters": None}
            meta["level/.zattrs"] = {"_ARRAY_DIMENSIONS": ["level"]}
            self.files[f"{dataset}/kerchunk/level/0"] = encoded(np.asarray(levels, "<i8"))
            dims = ["time", "level", "value"]
        for name in variables:
            meta[f"{name}/.zarray"] = {"shape": [seconds.size] + ([len(levels)] if levels is not None else []) + [40],
                                       "chunks": [1] * (len(dims) - 1) + [40], "dtype": "<f8",
                                       "compressor": {"id": "gribscan.rawgrib"}, "fill_value": 9999}
            meta[f"{name}/.zattrs"] = {"_ARRAY_DIMENSIONS": dims}
        self.files[f"{dataset}/kerchunk/.zmetadata"] = json.dumps({"metadata": meta}).encode()
        return seconds.size


LAND = np.zeros((5, 8), bool)
LAND[:, :4] = True                              # land west of 180 deg, sea east of it
BASE = {"z": 50000.0, "t": 250.0, "u": 10.0, "v": -5.0, "q": 1e-3, "w": 0.1, "msl": 101000.0, "sp": 95000.0,
        "2t": 280.0, "2d": 275.0, "10u": 3.0, "10v": 1.0, "tcc": 0.5, "lcc": 0.3, "mcc": 0.2, "hcc": 0.1,
        "tcw": 21.0, "tcwv": 20.0, "sd": 0.01, "skt": 281.0, "sst": 290.0, "ci": 0.2, "vsw": 0.3, "sot": 282.0}


def field_values(param, level=None):
    value = BASE[param]
    if param == "z":
        value = 9.80665 * 7000.0 * np.log(1000.0 / level)       # an isothermal-looking profile
    elif param == "t":
        value = 200.0 + 0.08 * level
    values = np.full((5, 8), value)
    if param in ("sst", "ci"):
        values[LAND] = np.nan                    # sea points only, as published
    return values


def service_for(experiment="hist-1950", label="v20240304", times_of=None, constants=True):
    """A fake service with the three collections of one member around 2020-01-01."""
    c, svc = card(), FakeService()
    axis = np.arange(np.datetime64("2019-12-31T06", "s"), np.datetime64("2020-01-02T06", "s"), 6 * HOUR)
    plevels, soil = c["pressure_levels"]["values"], [1, 2, 3, 4]
    for key, levels in [("pl", plevels), ("sfc", None), ("soil", soil)]:
        dataset = ef.dataset_id(c["dkrz"], experiment, label, c["collections"][key])
        times = (times_of or {}).get(key, axis)
        svc.add_dataset(dataset, times, levels, sorted(PUBLISHED[key]))
        for it, t in enumerate(times):
            if t not in TIMES:
                continue
            for param in {s["param"] for s in c["variables"].values() if s["collection"] == key}:
                for il, level in enumerate(levels if levels is not None else [None]):
                    kind = {"pl": "pl", "soil": "soil"}.get(key, "sfc")
                    path = f"{dataset}/kerchunk/{param}/{it}" + ("" if level is None else f".{il}") + ".0"
                    svc.files[path] = grib(field_values(param, level), t, level, kind,
                                           missing=param in ("sst", "ci"))
    if constants:
        const = c["static_fields"]["dataset"]
        meta = {f"{p}/.zarray": {"shape": [40], "chunks": [40]} for p in ("z", "lsm")}
        svc.files[f"{const}/kerchunk/.zmetadata"] = json.dumps({"metadata": meta}).encode()
        svc.files[f"{const}/kerchunk/z/0"] = grib(np.where(LAND, 300.0 * 9.80665, 0.0))
        svc.files[f"{const}/kerchunk/lsm/0"] = grib(LAND.astype(float))
    return svc


def collections(svc, experiment="hist-1950", label="v20240304", cache_dir=None):
    c = card()
    return {key: ef.Collection(svc, ef.dataset_id(c["dkrz"], experiment, label, c["collections"][key]), cache_dir)
            for key in ("pl", "sfc", "soil")}


# ---------------------------------------------------------------- experiment, member, times

def test_experiment_follows_the_date_unless_overridden():
    dkrz = card()["dkrz"]
    assert ef.experiment_for("2014-12-31", dkrz) == "hist-1950"
    assert ef.experiment_for("2015-01-02", dkrz) == "highres-future-ssp245"
    assert ef.experiment_for("2010-06-01", dkrz, "ssp245") == "highres-future-ssp245"
    assert ef.experiment_for("2060-06-01", dkrz, "hist-1950") == "hist-1950"
    with pytest.raises(ValueError, match="Unknown IFS-FESOM2-SR experiment"):
        ef.experiment_for("2060-06-01", dkrz, "ssp585")


def test_members_and_dataset_ids():
    dkrz = card()["dkrz"]
    assert ef.member_label(dkrz) == ("r1i1p1f1", "v20240304")
    assert ef.member_label(dkrz, "r3i1p1f1") == ("r3i1p1f1", "r3i1p1f1")
    with pytest.raises(ValueError, match="Unknown IFS-FESOM2-SR member"):
        ef.member_label(dkrz, "r4i1p1f1")
    assert (ef.dataset_id(dkrz, "hist-1950", "v20240304", "atmos.gr025.3D_6hourly")
            == "ifs-fesom2-sr.hist-1950.v20240304.atmos.gr025.3D_6hourly")


def test_unresolved_autosubmit_placeholders_are_unset():
    assert ef._setting({"IC_MEMBER": "%MODEL.ICS_MEMBER%"}, "IC_MEMBER") is None
    assert ef._setting({"IC_MEMBER": ""}, "IC_MEMBER") is None
    assert ef._setting({"IC_MEMBER": "r2i1p1f1"}, "IC_MEMBER") == "r2i1p1f1"


def test_ic_times():
    assert TIMES.tolist() == [np.datetime64("2020-01-01T00", "s").item(), np.datetime64("2020-01-01T06", "s").item()]


def test_time_decoding_drops_the_fill_value():
    values = np.array([21600, 43200, FILL])
    out = ef.decode_time(values, {"units": "seconds since 1970-01-01T00:00:00"}, FILL)
    assert out[:2].tolist() == [np.datetime64("1970-01-01T06", "s").item(), np.datetime64("1970-01-01T12", "s").item()]
    assert np.isnat(out[2])
    assert ef.decode_time(np.array([1]), {"units": "days since 2000-01-01 00:00:00"})[0] == np.datetime64("2000-01-02")
    with pytest.raises(ValueError, match="calendar"):
        ef.decode_time(values, {"units": "seconds since 1970-01-01", "calendar": "360_day"})


# ---------------------------------------------------------------- HTTP back-off

class Response:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}

    def raise_for_status(self):
        raise RuntimeError(f"HTTP {self.status_code}")


class Session:
    def __init__(self, answers):
        self.answers, self.urls = list(answers), []

    def get(self, url, timeout):
        self.urls.append(url)
        return self.answers.pop(0)


def client_with(answers, retries=4):
    pytest.importorskip("requests")
    sleeps = []
    client = ef.Client("https://example.org/datasets/", retries=retries, sleep=sleeps.append)
    session = Session(answers)
    client._session = lambda: session
    return client, session, sleeps


def test_client_backs_off_on_429_and_5xx():
    client, session, sleeps = client_with([Response(429, headers={"Retry-After": "30"}), Response(503),
                                           Response(200, b"ok")])
    assert client.get("x/kerchunk/.zmetadata") == b"ok"
    assert session.urls[0] == "https://example.org/datasets/x/kerchunk/.zmetadata"
    assert len(sleeps) == 2 and sleeps[0] >= 30 and client.requests == 3


def test_client_gives_up_and_reports_missing_data():
    client, _, _ = client_with([Response(404)])
    with pytest.raises(ef.NotAvailable):
        client.get("missing")
    client, _, sleeps = client_with([Response(500)] * 3, retries=3)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        client.get("broken")
    assert len(sleeps) == 2
    client, _, _ = client_with([Response(403)])
    with pytest.raises(RuntimeError, match="HTTP 403"):
        client.get("forbidden")


# ---------------------------------------------------------------- metadata, time axes, chunks

def test_collection_reads_padded_time_axis_levels_and_caches_them(tmp_path):
    svc = service_for()
    pl = collections(svc, cache_dir=str(tmp_path))["pl"]
    assert pl.times[0] == np.datetime64("2019-12-31T06") and pl.times.size == 8 and not np.isnat(pl.times).any()
    assert pl.levels.tolist() == card()["pressure_levels"]["values"]
    assert pl.time_index(TIMES[0]) == 3 and pl.level_index(1000) == 18
    assert pl.chunk_path("t", 3, 18) == "ifs-fesom2-sr.hist-1950.v20240304.atmos.gr025.3D_6hourly/kerchunk/t/3.18.0"
    before = svc.requests
    again = collections(svc, cache_dir=str(tmp_path))
    assert svc.requests == before                                     # every start date reuses the metadata
    assert again["pl"].times.tolist() == pl.times.tolist() and again["sfc"].levels is None


def test_missing_states_and_layouts_are_reported():
    gap = np.array(["2019-12-31T18", "2020-01-01T06"], dtype="datetime64[s]")   # no 2020-01-01 00 UTC
    cols = collections(service_for(times_of={"sfc": gap}))
    with pytest.raises(ef.NotAvailable, match="no state at 2020-01-01T00:00:00 .*coverage 2019-12-31T18:00:00"):
        cols["sfc"].time_index(TIMES[0])
    with pytest.raises(ef.NotAvailable, match="no level 2"):
        cols["pl"].level_index(2)
    with pytest.raises(ef.NotAvailable, match="no variable"):
        cols["pl"].chunk_path("clwc", 0, 0)
    cols["pl"].meta["t/.zarray"]["chunks"] = [3, 1, 40]
    with pytest.raises(ValueError, match="Unexpected layout"):
        cols["pl"].chunk_path("t", 0, 0)
    with pytest.raises(ef.NotAvailable, match="not on the km-scale cloud"):
        collections(service_for(), experiment="highres-future-ssp245")


# ---------------------------------------------------------------- GRIB decoding

def test_decode_message_checks_grid_time_and_level(coarse_grid):
    values = np.arange(40.0).reshape(5, 8)
    values[0, 0] = np.nan
    message = grib(values, TIMES[1], 850, "pl", missing=True)
    out = ef.decode_message(message, TIMES[1], 850)
    assert out.dtype == np.float32 and out.shape == (5, 8)
    assert np.isnan(out[0, 0]) and out[4, 7] == pytest.approx(39.0)
    with pytest.raises(ValueError, match="expected 2020-01-01T00"):
        ef.decode_message(message, TIMES[0], 850)
    with pytest.raises(ValueError, match="expected 500"):
        ef.decode_message(message, TIMES[1], 500)
    with pytest.raises(ValueError, match="Unexpected grid"):
        ef.decode_message(grib(np.zeros((3, 8)), nlat=3))
    with pytest.raises(ValueError, match="Unexpected grid"):          # south to north
        ef.decode_message(grib(np.zeros((5, 8)), first_lat=-90.0))


# ---------------------------------------------------------------- card and assembly

def test_card_fields_are_published_and_cover_the_standard():
    c, std = card(), standard()["variables"]["data"]
    assert set(c["variables"]) <= set(std)
    for code, spec in c["variables"].items():
        assert spec["param"] in PUBLISHED[spec["collection"]], (code, spec)
    missing = {std[code]["short_name"] for code in set(std) - set(c["variables"]) if not std[code].get("optional")}
    fallback = {v["name"] for name in ("static", "climatology")
                for v in yaml.safe_load((ROOT / f"conf/cards/ics/{name}_card.yml").read_text())["variables"].values()}
    assert missing == {"slt", "sdor", "slor", "lsm", "orog", "u100", "v100", "clwc", "ciwc"}
    assert missing - {"orog"} <= fallback and "z" in fallback                      # orog: 'z' of the static file
    assert set(c["static_fields"]["variables"]) == {"orog", "lsm"}


def test_requests_cover_every_field():
    wanted = ef.field_requests(card(), standard()["variables"]["data"])
    assert set(wanted["pl"]) == {"z", "t", "u", "v", "q", "w"}
    assert all(levels == sorted(card()["pressure_levels"]["values"]) for levels in wanted["pl"].values())
    assert wanted["soil"] == {"vsw": [1, 2], "sot": [1, 2]}
    assert len(wanted["sfc"]) == 16 and all(v is None for v in wanted["sfc"].values())
    n = sum(len(levels or [None]) for params in wanted.values() for levels in params.values())
    assert n * len(TIMES) == 268                                       # GRIB messages per start date


def support_files(tmp_path):
    lat, lon = np.arange(-90., 91., 30.), np.arange(0., 360., 10.)
    shape = (lat.size, lon.size)
    static = xr.Dataset({name: (("latitude", "longitude"), np.full(shape, value))
                         for name, value in {"lsm": 0.5, "sdor": 1., "slor": .1, "z": 999. * 9.80665, "slt": 1.}.items()},
                        coords={"latitude": lat, "longitude": lon})
    levels = standard()["pressure_levels"]["values"]
    climate = xr.Dataset({name: (("hour", "level", "latitude", "longitude"),
                                 np.full((4, len(levels)) + shape, 1e-6, dtype="float32"))
                          for name in ("clwc", "ciwc")},
                         coords={"hour": [0, 6, 12, 18], "level": levels, "latitude": lat, "longitude": lon})
    for name in ("u100", "v100"):
        climate[name] = (("hour", "latitude", "longitude"), np.full((4,) + shape, 4.0, dtype="float32"))
    static.to_netcdf(tmp_path / "static.nc")
    climate.to_netcdf(tmp_path / "climatology.nc")
    return {"HPCROOTDIR": str(ROOT), "STATIC_DATA": str(tmp_path / "static.nc"),
            "CLIMATOLOGY_DATA": str(tmp_path / "climatology.nc")}


def test_prepared_ics_contain_the_whole_standard(tmp_path, coarse_grid):
    c, std = card(), standard()
    variables = std["variables"]["data"]
    svc = service_for()
    wanted = ef.field_requests(c, variables)
    fields = ef.read_fields(collections(svc), wanted, TIMES, max_parallel=3)
    assert len([p for p in svc.calls if "/kerchunk/" in p and p.endswith(".0")]) == 268
    dataset = ef.native_dataset(fields, c, variables, TIMES)
    out = ef.prepare_initial_conditions(dataset, support_files(tmp_path), c, std, ef.read_static_fields(svc, c))

    required = {v["short_name"] for v in variables.values() if not v.get("optional")}
    assert required <= set(out.data_vars)
    assert not variables_of_type_wave(variables) & set(out.data_vars)
    assert out.level.values.tolist() == std["pressure_levels"]["values"]
    assert out.latitude.values.tolist() == [90.0, 45.0, 0.0, -45.0, -90.0]
    assert out.time.values.tolist() == TIMES.astype("datetime64[ns]").tolist()
    assert out.t.dims == ("time", "level", "latitude", "longitude")
    assert out.sot.dims == ("time", "SoilLevel", "latitude", "longitude") and out.SoilLevel.values.tolist() == [1, 2]
    # Published fields pass unchanged; the 19 levels are kept, the others interpolated in log(p).
    assert float(out.t.sel(level=850).max()) == pytest.approx(268.0)
    assert float(out.z.sel(level=500).mean()) == pytest.approx(9.80665 * 7000.0 * np.log(2.0), rel=1e-5)
    assert float(out.z.sel(level=775).mean()) == pytest.approx(9.80665 * 7000.0 * np.log(1000 / 775), rel=1e-3)
    assert float(out.sd.max()) == pytest.approx(0.01) and float(out.swvl2.mean()) == pytest.approx(0.3)
    assert float(out.tcw.mean()) == pytest.approx(21.0)                # the simulation's own, not rebuilt
    # SST and sea ice of the same simulation, NaN over land.
    assert out.sst.isel(longitude=slice(0, 4)).isnull().all() and float(out.sst.max()) == pytest.approx(290.0)
    assert out.ci.isel(longitude=slice(0, 4)).isnull().all()
    # Surface geopotential and land-sea mask of the IFS Tco1279 constants, the rest of the static file.
    assert float(out.orog.isel(longitude=0).max()) == pytest.approx(300.0 * 9.80665) and float(out.orog.isel(longitude=7).max()) == 0
    assert out.lsm.values.tolist() == LAND.astype(float).tolist()
    assert "AMIP Tco1279" in out.orog.attrs["source"] and out.slt.attrs["source"] == "static support data"
    assert out.u100.attrs["source"] == "ERA5 climatology" and float(out.u100.mean()) == pytest.approx(4.0)
    assert out.z.attrs["units"] == variables[129]["units"]
    for name in out.data_vars:
        if name not in {"sst", "ci"}:
            assert np.isfinite(out[name]).all(), name
    assert all(out[n].dtype == np.float32 for n in ("t", "q", "sp", "skt", "sot", "tcw"))


def test_waves_come_from_the_era5_wave_climatology(tmp_path, coarse_grid):
    """With WAVE_CLIMATOLOGY_DATA the ICs hold the eleven wave fields, on the simulation's own sea."""
    c, std = card(), standard()
    variables = std["variables"]["data"]
    svc = service_for()
    fields = ef.read_fields(collections(svc), ef.field_requests(c, variables), TIMES)
    dataset = ef.native_dataset(fields, c, variables, TIMES)
    lat, lon = np.linspace(90.0, -90.0, 5), np.arange(8) * 45.0
    shape = (366, 2, 5, 8)
    waves = xr.Dataset({name: (("dayofyear", "hour", "latitude", "longitude"),
                               np.full(shape, 2.0 if name == "swh" else 0.5, dtype="float32"))
                        for name in ("swh", "mwp", "mwd", "cdww", "h1012", "h1214", "h1417", "h1721", "h2125",
                                     "h2530")},
                       coords={"dayofyear": np.arange(1, 367), "hour": [0, 6], "latitude": lat, "longitude": lon})
    waves["wmb"] = (("latitude", "longitude"), np.full((5, 8), 3000.0, dtype="float32"))
    waves.attrs["complete"] = "true"
    waves.to_zarr(tmp_path / "waves.zarr", zarr_format=2)
    config = {**support_files(tmp_path), "WAVE_CLIMATOLOGY_DATA": str(tmp_path / "waves.zarr")}
    out = ef.prepare_initial_conditions(dataset, config, c, std, ef.read_static_fields(svc, c))

    assert variables_of_type_wave(variables) <= set(out.data_vars)
    assert out.swh.dims == ("time", "latitude", "longitude")
    assert out.swh.isel(longitude=slice(0, 4)).isnull().all()             # land of the simulation
    assert float(out.swh.isel(longitude=slice(4, None)).min()) == pytest.approx(2.0)   # sea, ci 0.2: open water
    assert float(out.wmb.isel(longitude=7).min()) == 3000.0
    assert "climatology" in out.swh.attrs["source"] and "IFS-FESOM2-SR" in out.swh.attrs["fallback_reason"]
    assert "wave_fields" in ef.wave_attributes(out, variables)


def variables_of_type_wave(variables):
    return {v["short_name"] for v in variables.values() if v["type"] == "wave"}


def test_assembly_refuses_non_finite_fields(tmp_path, coarse_grid):
    c, std = card(), standard()
    variables = std["variables"]["data"]
    svc = service_for()
    fields = ef.read_fields(collections(svc), ef.field_requests(c, variables), TIMES)
    fields[("sfc", "2t", None)][0, 0, 0] = np.nan
    dataset = ef.native_dataset(fields, c, variables, TIMES)
    with pytest.raises(ValueError, match="Non-finite values .*: t2m"):
        ef.prepare_initial_conditions(dataset, support_files(tmp_path), c, std)


def test_a_wrongly_indexed_message_stops_the_download(coarse_grid):
    c = card()
    svc = service_for()
    cols = collections(svc)
    path = cols["sfc"].chunk_path("2t", cols["sfc"].time_index(TIMES[1]))
    svc.files[path] = grib(field_values("2t"), TIMES[1] + 6 * HOUR)       # the next state behind the index
    with pytest.raises(ValueError, match="expected 2020-01-01T06"):
        ef.read_fields(cols, ef.field_requests(c, standard()["variables"]["data"]), TIMES)


# ---------------------------------------------------------------- wiring

def test_job_scripts_and_platforms_know_the_source():
    prepare = (ROOT / "templates/prepare_ics.sh").read_text()
    assert '"$IC_SOURCE" = "eerie-fesom"' in prepare and "prepare_ics_eerie_fesom" in prepare
    assert "download_eerie_fesom.py" in (ROOT / "lib/functions.sh").read_text()
    for platform in ("FELIPE", "MARENOSTRUM5"):
        job = yaml.safe_load((ROOT / f"conf/jobs/{platform}/ics/eerie-fesom/eerie-fesom.yml").read_text())
        assert job["JOBS"]["PREPARE_ICS"]["FILE"] == "templates/prepare_ics.sh,templates/config.yml"


@pytest.fixture()
def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "dashboard"))
    monkeypatch.setenv("AIUQ_STATE_DIR", str(ROOT / ".pytest_cache" / "aiuq-dash-state"))
    for name in [n for n in sys.modules if n == "aiuq_dash" or n.startswith("aiuq_dash.")]:
        monkeypatch.delitem(sys.modules, name)
    from aiuq_dash import launcher as module
    variables = [{"name": v["short_name"], "type": v["type"], "pack": v.get("pack")}
                 for v in standard()["variables"]["data"].values()]
    checkpoint = {"name": "stochastic_1_4_deg.pkl", "present": True, "ensemble": True,
                  "support": {"era5": "ok", "eerie-fesom": "wip"}}
    model = {"name": "neuralgcm", "label": "NeuralGCM", "on_platform": True, "amip": True,
             "checkpoints": [checkpoint], "variables": variables, "levels": [500, 850]}
    opts = {"models": [model], "ics": ["era5", "eerie-fesom"], "checkpoints_checked": False, "store_by_ics": {},
            "compression": {"supported": True}}
    monkeypatch.setattr(module, "options", lambda branch: opts)
    return module


def launcher_errors(launcher, **changes):
    cfg = {"branch": "main", "model": "neuralgcm", "checkpoint": "stochastic_1_4_deg.pkl", "ics": "eerie-fesom",
           "run_type": "hindcast", "members": 2, "dates": ["20600701"], "chunk_size": 2, "num_chunks": 1,
           "out_vars": ["t"], "out_levs": [500], "out_res": "1", "out_freq": "daily", "description": "test"}
    _, errors, warnings = launcher.validate({**cfg, **changes})
    return errors, warnings


def test_launcher_allows_hindcasts_in_the_covered_dates_only(launcher):
    assert launcher.MATRIX_ICS["EERIE coupled (IFS-FESOM2-SR)"] == "eerie-fesom"
    errors, warnings = launcher_errors(launcher)
    assert not errors, errors
    assert any("work in progress" in w for w in warnings)
    errors, _ = launcher_errors(launcher, run_type="amip")
    assert any("hindcasts only" in e for e in errors), errors
    errors, _ = launcher_errors(launcher, dates=["19650701", "19700101", "19700102", "20150101", "20991231"])
    message = [e for e in errors if "IFS-FESOM2-SR has 6-hourly states" in e]
    assert message and "19650701, 19700101, 20150101" in message[0] and "19700102" not in message[0]
    assert not launcher_errors(launcher, run_type="amip", ics="era5")[0]
