"""runscripts/build_static.py and build_aifs_grid.py: the files they write and their checks, without network."""
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
import pytest

RUNSCRIPTS = Path(__file__).resolve().parents[1] / "runscripts"
eccodes = pytest.importorskip("eccodes")


def load(name):
    spec = importlib.util.spec_from_file_location(name, RUNSCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# aifs_grid.txt ==============================================================================================

@pytest.fixture(scope="module")
def grid():
    return load("build_aifs_grid")


@pytest.fixture(scope="module")
def grid_file(grid, tmp_path_factory):
    path = tmp_path_factory.mktemp("grid") / "aifs_grid.txt"
    assert grid.main(["--output", str(path)]) == 0
    return path


def test_grid_is_n320(grid, grid_file):
    found = grid.read(grid_file)
    lat, lon = np.array(found["yvals"]), np.array(found["xvals"])
    assert found["gridtype"] == "unstructured" and int(found["gridsize"]) == lat.size == lon.size == 542080
    starts = np.flatnonzero(np.r_[True, np.diff(lat) != 0])
    points = np.diff(np.r_[starts, lat.size])
    handle = eccodes.codes_grib_new_from_samples("reduced_gg_pl_320_grib2")
    assert np.array_equal(points, eccodes.codes_get_array(handle, "pl"))
    eccodes.codes_release(handle)
    nodes, _ = np.polynomial.legendre.leggauss(640)
    assert np.allclose(lat[starts], np.degrees(np.arcsin(nodes))[::-1], rtol=0, atol=1e-11)
    assert np.array_equal(lon, np.concatenate([360 * np.arange(n) / n for n in points]))
    assert not list(grid_file.parent.glob("*.part"))


def test_grid_is_not_overwritten(grid, grid_file, tmp_path, capsys):
    path = tmp_path / "g.txt"
    path.write_text("mine")
    assert grid.main(["--output", str(path)]) == 1
    assert path.read_text() == "mine" and "--replace" in capsys.readouterr().err
    assert grid.main(["--output", str(path), "--replace"]) == 0
    assert path.read_bytes() == grid_file.read_bytes()


@pytest.mark.parametrize("change, problem", [
    (lambda t: t, None),
    (lambda t: t[:len(t) // 2], "values instead of 542080"),
    (lambda t: t.replace("= unstructured", "= curvilinear"), "gridtype"),
    (lambda t: t.replace("yvals = 89.7", "yvals = 88.7"), "yvals differs"),
    (lambda t: "", "gridsize is None"),
    (lambda t: "not a grid", "cannot be read")])
def test_grid_check(grid, grid_file, tmp_path, capsys, change, problem):
    path = tmp_path / "g.txt"
    path.write_text(change(grid_file.read_text()))
    assert grid.main(["--check", str(path)]) == (1 if problem else 0)
    assert (problem or "") in capsys.readouterr().err


# AIUQ-static.nc =============================================================================================

@pytest.fixture(scope="module")
def static():
    return load("build_static")


def planet(static):
    """Plausible fields on the grid of the file: land in Antarctica and in boxes around the places that are checked."""
    lat, lon = np.meshgrid(static.LATITUDE, static.LONGITUDE, indexing="ij")
    land = lat < -70
    for y, x, is_land in static.PLACES.values():
        if is_land:
            land |= (abs(lat - y) < 12) & (abs(lon - x) < 20)
    land = land.astype("f8")
    return {"lsm": land, "sdor": 500 * land, "slor": 0.1 * land, "z": 50000. * land, "slt": (6 * land).astype("f4")}


def grib(name, values, date):
    """GRIB message as in Open Data: north to south, longitudes from 180."""
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    for key, value in {"Ni": 1440, "Nj": 721, "latitudeOfFirstGridPointInDegrees": 90,
                       "latitudeOfLastGridPointInDegrees": -90, "longitudeOfFirstGridPointInDegrees": 180,
                       "longitudeOfLastGridPointInDegrees": 179.75, "iDirectionIncrementInDegrees": 0.25,
                       "jDirectionIncrementInDegrees": 0.25, "dataDate": int(date.strftime("%Y%m%d")),
                       "dataTime": date.hour * 100, "bitsPerValue": 16}.items():
        eccodes.codes_set(handle, key, value)
    eccodes.codes_set(handle, "shortName", name)
    eccodes.codes_set_values(handle, np.roll(values, 720, axis=1)[::-1].ravel())
    message = eccodes.codes_get_message(handle)
    eccodes.codes_release(handle)
    return message


@pytest.fixture
def web(static, monkeypatch):
    """The two sources in memory; `down` are the starts of the addresses that do not answer."""
    fields, files = planet(static), {}
    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)
    files[static.ERA5 + "/soil_type/.zarray"] = json.dumps({
        "zarr_format": 2, "chunks": [1, 721, 1440], "order": "C", "filters": None, "dtype": "<f4",
        "compressor": codec.get_config()}).encode()
    files[static.ERA5 + "/soil_type/1051896.0.0"] = codec.encode(np.ascontiguousarray(fields["slt"][::-1]))
    content, index = b"other fields", []
    for name in ("z", "lsm", "slor", "sdor"):
        message = grib(name, fields[name], static.DATE)
        index.append(json.dumps({"param": name, "levtype": "sfc", "_offset": len(content), "_length": len(message)}))
        content += message
    for archive in static.OPEN_DATA:
        url = archive + "/20260123/06z/ifs/0p25/scda/20260123060000-0h-scda-fc"
        files[url + ".index"], files[url + ".grib2"] = "\n".join(index).encode(), content

    class Web:
        down, asked = (), []

    web = Web()
    web.files, web.fields, web.asked = files, fields, []

    def fetch(url, start=None, length=None):
        web.asked.append(url)
        if url not in files or url.startswith(tuple(web.down)):
            raise static.BuildError(f"{url}: HTTP error 404")
        return files[url][start:start + length] if length else files[url]

    monkeypatch.setattr(static, "fetch", fetch)
    return web


def test_static_file(static, web, tmp_path, capsys):
    path = tmp_path / "static.nc"
    assert static.main(["--output", str(path)]) == 0, capsys.readouterr().err
    with netCDF4.Dataset(path) as out:
        assert np.array_equal(out["latitude"][:], np.linspace(-90, 90, 721))
        assert np.array_equal(out["longitude"][:], np.arange(1440) / 4)
        for name, expected in web.fields.items():
            assert out[name].dimensions == ("latitude", "longitude")
            assert np.allclose(out[name][:], expected, rtol=1e-3, atol=1e-5), name
        assert "CC BY 4.0" in out.license and out.open_data_date == "2026-01-23T06:00:00Z"
        assert "Copernicus Climate Change Service" in out.attribution and "ECMWF Open Data" in out.attribution
    assert static.main(["--check", str(path)]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["static.nc"]
    again = tmp_path / "again.nc"
    assert static.main(["--output", str(again)]) == 0 and again.read_bytes() == path.read_bytes()


def test_static_file_is_not_overwritten(static, web, tmp_path):
    path = tmp_path / "static.nc"
    path.write_bytes(b"mine")
    assert static.main(["--output", str(path)]) == 1
    assert path.read_bytes() == b"mine" and not web.asked
    assert static.main(["--output", str(path), "--replace"]) == 0
    assert static.main(["--check", str(path)]) == 0


def test_second_archive_and_failures(static, web, tmp_path, capsys):
    path = tmp_path / "static.nc"
    web.down = [static.OPEN_DATA[0]]
    assert static.main(["--output", str(path)]) == 0
    with netCDF4.Dataset(path) as out:
        assert out["z"].source.startswith(static.OPEN_DATA[1]) and "gcp-public-data-arco-era5" in out["slt"].source
    old = path.read_bytes()
    web.down = static.OPEN_DATA
    assert static.main(["--output", str(path), "--replace"]) == 1
    assert "no archive" in capsys.readouterr().err
    web.down = []
    url = static.ERA5 + "/soil_type/1051896.0.0"                        # a source that is upside down
    web.files[url] = numcodecs.Blosc().encode(np.ascontiguousarray(web.fields["slt"]))
    assert static.main(["--output", str(path), "--replace"]) == 1
    assert "slt is upside down" in capsys.readouterr().err
    assert path.read_bytes() == old and [p.name for p in tmp_path.iterdir()] == ["static.nc"]


def test_grib_message_must_be_the_requested_one(static):
    lsm = planet(static)["lsm"]
    message = grib("lsm", lsm, static.DATE)
    assert np.allclose(static.decode_grib(message, "lsm", static.DATE), lsm, atol=1e-4)
    for name, date in (("z", static.DATE), ("lsm", datetime(2026, 1, 24, 6))):
        with pytest.raises(static.BuildError, match="unexpected GRIB message"):
            static.decode_grib(message, name, date)
    with pytest.raises(static.BuildError):
        static.decode_grib(b"not GRIB", "lsm", static.DATE)


@pytest.mark.parametrize("name", ["lsm", "sdor", "slor", "z", "slt"])
@pytest.mark.parametrize("turn", [lambda v: v[::-1], lambda v: v[:, ::-1], lambda v: np.roll(v, 720, axis=1)],
                         ids=["upside-down", "mirrored", "shifted"])
def test_wrong_orientation_is_found_in_every_field(static, name, turn):
    fields = planet(static)
    assert static.check_fields(fields) == []
    fields[name] = turn(fields[name])
    problems = static.check_fields(fields)
    assert problems and all(problem.startswith(name) for problem in problems)


def test_wrong_values_are_found(static):
    for name, change, problem in (("z", lambda v: v / 9.80665, "z has values"), ("slt", lambda v: v * 0.99, "slt has"),
                                  ("sdor", lambda v: v * 0, "sdor has values"),
                                  ("lsm", lambda v: np.where(v > 0, np.nan, v), "lsm has .* missing")):
        fields = planet(static)
        fields[name] = change(fields[name])
        with pytest.raises(AssertionError, match=problem):
            assert not static.check_fields(fields), static.check_fields(fields)


def test_check_reports_other_files(static, web, tmp_path, capsys):
    path = tmp_path / "other.nc"
    assert static.main(["--check", str(path)]) == 1
    path.write_bytes(b"not netCDF")
    assert static.main(["--check", str(path)]) == 1
    fields = planet(static)
    static.write(path, {k: v for k, v in fields.items() if k != "slt"}, dict.fromkeys(fields, "x"), static.DATE)
    assert static.main(["--check", str(path)]) == 1
    assert "without slt" in capsys.readouterr().err
