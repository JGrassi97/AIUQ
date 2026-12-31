"""ERA5 initial conditions, from a small archive in memory: every field, soil layer and longitude in its place."""
from pathlib import Path
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

pytest.importorskip("gcsfs")
pytest.importorskip("zarr")
pytest.importorskip("scipy")
pytest.importorskip("netCDF4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runscripts"))
import download_era5  # noqa: E402

START = np.datetime64("2020-01-01T00", "ns")
LAT = np.array([90.0, 0.0, -90.0])                              # north to south, as ERA5
LON = np.array([-180.0, -90.0, 0.0, 90.0])                      # to be stored as 180, 270, 0, 90
LEVELS = yaml.safe_load((ROOT / "conf/AIUQ-st/v100/pressure_levels.yml").read_text())["values"]

# Fields of the archive -> name in the initial conditions. Each gets its own values. The mapping of all the fields is
# checked in test_card_mappings.py; these are the ones easy to take for each other.
RENAMED = {"u_component_of_wind": "u", "v_component_of_wind": "v", "10m_u_component_of_wind": "u10",
           "10m_v_component_of_wind": "v10", "volumetric_soil_water_layer_1": "swvl1",
           "volumetric_soil_water_layer_2": "swvl2"}
SOIL_TEMPERATURE = {1: "soil_temperature_level_1", 2: "soil_temperature_level_2"}
STATIC = ["slt", "sdor", "slor", "lsm", "z"]


def pattern(latitude, longitude):
    """A value for each point of the globe, whatever the longitude convention."""
    return np.asarray(latitude)[:, None] / 10 + np.asarray(longitude)[None, :] % 360 / 1000


def era5_archive():
    """24 hourly steps of every field the card asks for: 1000 x field number + hour + level / 10000 + pattern."""
    card = yaml.safe_load((ROOT / "conf/cards/ics/era5_card.yml").read_text())
    on_levels = {"geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity",
                 "vertical_velocity", "specific_cloud_liquid_water_content", "specific_cloud_ice_water_content"}
    names = [spec["name"] for spec in card["variables"].values() if not spec.get("derived")]
    names = [name for name in names if name != "soil_temperature"] + list(SOIL_TEMPERATURE.values())
    archive = xr.Dataset(coords={"time": START + np.arange(24) * np.timedelta64(1, "h"),
                                 "level": ("level", LEVELS, {"units": "Hectopascal(hPa)"}),
                                 "latitude": LAT, "longitude": LON})
    surface = np.arange(24.0)[:, None, None] + pattern(LAT, LON)
    base = {}
    for number, name in enumerate(names, start=1):
        base[name] = 1000.0 * number
        if name in on_levels:
            values = surface[:, None] + np.array(LEVELS)[None, :, None, None] / 10000
            archive[name] = (("time", "level", "latitude", "longitude"), base[name] + values)
        else:
            archive[name] = (("time", "latitude", "longitude"), base[name] + surface)
    return archive, base


@pytest.fixture(scope="module")
def initial_conditions(tmp_path_factory):
    """(initial conditions written by download_era5.py with the real cards, {archive field: its base value})."""
    folder = tmp_path_factory.mktemp("era5")
    archive, base = era5_archive()
    # The static file runs south to north, with longitudes from 0 to 360.
    south_north, east = LAT[::-1], np.array([0.0, 90.0, 180.0, 270.0])
    xr.Dataset({name: (("latitude", "longitude"), 1000.0 * number + pattern(south_north, east))
                for number, name in enumerate(STATIC, start=1)},
               coords={"latitude": south_north, "longitude": east}).to_netcdf(folder / "static.nc")
    config = {"INI_DATA_PATH": str(folder / "ics" / "era5.zarr"), "STATIC_DATA": str(folder / "static.nc"),
              "START_TIME": "2020-01-01", "END_TIME": "2020-01-02", "HPCROOTDIR": str(ROOT), "IC_NAME": "era5",
              "STD_VERSION": "v100", "MODEL_NAME": "neuralgcm"}
    file_system = type("FileSystem", (), {"get_mapper": staticmethod(lambda path: "archive")})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(download_era5, "parse_arguments", lambda: type("Args", (), {"config": None}))
        patch.setattr(download_era5, "read_config", lambda path: config)
        patch.setattr(download_era5.gcsfs, "GCSFileSystem", lambda token: file_system)
        patch.setattr(xr, "open_zarr", lambda store, **kwargs: archive)
        download_era5.main()
    with xr.open_zarr(config["INI_DATA_PATH"]) as written:
        return written.load(), base


def expected(base):
    """Values at 00 and 06 UTC on the stored grid: (time, latitude, longitude)."""
    return base + np.array([0.0, 6.0])[:, None, None] + pattern(LAT, [0.0, 90.0, 180.0, 270.0])


def test_soil_temperature_layers_are_distinct_and_in_order(initial_conditions):
    out, base = initial_conditions
    assert out.sot.SoilLevel.values.tolist() == [1, 2]
    for layer, name in SOIL_TEMPERATURE.items():
        values = out.sot.sel(SoilLevel=layer).transpose("time", "latitude", "longitude")
        assert np.allclose(values, expected(base[name]), atol=1e-6), f"soil layer {layer}"


@pytest.mark.parametrize("source", RENAMED)
def test_fields_keep_their_values_under_the_standard_name(initial_conditions, source):
    out, base = initial_conditions
    field = out[RENAMED[source]]
    if "level" in field.dims:
        assert field.level.values.tolist() == LEVELS
        for level in (LEVELS[0], LEVELS[-1]):
            values = field.sel(level=level).transpose("time", "latitude", "longitude")
            assert np.allclose(values, expected(base[source]) + level / 10000, atol=1e-6), level
    else:
        assert np.allclose(field.transpose("time", "latitude", "longitude"), expected(base[source]), atol=1e-6)


def test_longitudes_run_from_0_to_360_and_carry_their_values(initial_conditions):
    out, base = initial_conditions
    assert out.longitude.values.tolist() == [0.0, 90.0, 180.0, 270.0]
    assert out.latitude.values.tolist() == LAT.tolist()
    west = out.t2m.sel(longitude=270.0, latitude=0.0).values                  # 90 W in the archive
    assert np.allclose(west, base["2m_temperature"] + np.array([0.27, 6.27]), atol=1e-6)


def test_static_fields_are_on_the_same_grid(initial_conditions):
    out, _ = initial_conditions
    for number, name in enumerate(STATIC, start=1):
        field = out["orog" if name == "z" else name].transpose("latitude", "longitude")
        assert np.allclose(field, 1000.0 * number + pattern(LAT, [0.0, 90.0, 180.0, 270.0]), atol=1e-6), name
