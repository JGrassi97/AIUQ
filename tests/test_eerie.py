"""MARS mapping and IC fallback contracts, without model/GPU dependencies."""
from pathlib import Path
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

pytest.importorskip("ecmwfapi")
pytest.importorskip("cfgrib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runscripts"))
from download_eerie import (
    add_fallback, build_base_request, build_request, ic_source, mars_variables, normalize_soil,
    source_attributes,
)
from AIUQst_lib.pressure_levels import G, RD, check_pressure_levels


def card(name):
    return yaml.safe_load((ROOT / f"conf/cards/ics/{name}_card.yml").read_text())


def test_requests_match_historical_archive():
    eerie = card("eerie")
    standard = yaml.safe_load((ROOT / "conf/AIUQ-st/v100/variables.yml").read_text())["data"]
    params = mars_variables(eerie, standard)
    source = ic_source(eerie)
    base = build_base_request("1980-01-01", ".25/.25", source["expver"], source["realization"])
    # The 10-member Tco399 ensemble, member 1: the simulation of the verification store.
    assert (base["class"], base["expver"], base["realization"]) == ("ed", "0002", "1")
    assert base["time"] == "00:00:00/06:00:00"
    assert params["sol"] == [260199, 260360]
    assert not {228246, 228247}.intersection(params["sfc"])
    assert not any(140000 <= p < 141000 for p in params["sfc"])   # no wave fields from EERIE
    assert build_request(base, "sol", params["sol"])["levelist"] == "1/2"
    assert "levelist" not in build_request(base, "sfc", params["sfc"])


def test_source_is_an_explicit_experiment_setting():
    eerie = card("eerie")
    assert ic_source(eerie, {"IC_EXPERIMENT": "%MODEL.ICS_EXPERIMENT%", "IC_MEMBER": ""}) == ic_source(eerie)
    # Autosubmit hands an unquoted 0001 over as 1; members may be written r03.
    single = ic_source(eerie, {"IC_EXPERIMENT": "1", "IC_MEMBER": "1"})
    assert (single["expver"], single["realization"]) == ("0001", 1) and "Tco1279" in single["description"]
    member = ic_source(eerie, {"IC_MEMBER": "r03"})
    assert (member["expver"], member["realization"]) == ("0002", 3) and "Tco399" in member["description"]
    request = build_base_request("1991-01-01", ".25/.25", member["expver"], member["realization"])
    assert (request["expver"], request["realization"]) == ("0002", "3")
    with pytest.raises(ValueError, match="no realization 2"):        # the 9 km run has one member
        ic_source(eerie, {"IC_EXPERIMENT": "0001", "IC_MEMBER": "2"})
    with pytest.raises(ValueError, match="Unknown EERIE expver"):
        ic_source(eerie, {"IC_EXPERIMENT": "0003"})
    with pytest.raises(ValueError, match="not a realization number"):
        ic_source(eerie, {"IC_MEMBER": "r1i1p1f1"})


def test_source_attributes_name_class_expver_realization_date_and_time():
    attrs = source_attributes(ic_source(card("eerie")), "1991-01-01")
    assert attrs["aiuq_ics_class"] == "ed" and attrs["aiuq_ics_expver"] == "0002"
    assert attrs["aiuq_ics_realization"] == "1" and attrs["aiuq_ics_date"] == "1991-01-01"
    assert attrs["aiuq_ics_time"] == "00:00 and 06:00 UTC, instantaneous"
    assert "expver=0002 realization=1" in attrs["aiuq_ics_source"] and "Tco399" in attrs["aiuq_ics_source"]
    assert (attrs["aiuq_ics_experiment"], attrs["aiuq_ics_member"]) == ("0002", "1")


def test_soil_moisture_uses_actual_layers():
    ds = xr.Dataset({"vsw": (("soilLayer", "latitude", "longitude"),
                             np.array([[[0.1]], [[0.3]]]))},
                    coords={"soilLayer": [1., 2.], "latitude": [45.], "longitude": [7.]})
    out = normalize_soil(ds, card("eerie"))
    assert out.swvl1.item() == 0.1
    assert out.swvl2.item() == 0.3
    assert "soilLayer" not in out.swvl1.coords


def target():
    return xr.Dataset(coords={"time": np.array(["1980-01-01T00", "1980-01-01T06"],
                                               dtype="datetime64[ns]"),
                              "latitude": [46., 45.], "longitude": [7., 8.]})


def winds():
    return {228246: {"short_name": "u100", "long_name": "U wind", "units": "m s**-1"},
            228247: {"short_name": "v100", "long_name": "V wind", "units": "m s**-1"}}


def test_climatology_selects_utc_06_and_aligns_latitude(tmp_path):
    values = np.arange(24)[:, None, None] + np.array([45., 46.])[None, :, None]
    values = np.broadcast_to(values, (24, 2, 2))
    climate = xr.Dataset({"u100": (("hour", "latitude", "longitude"), values),
                          "v100": (("hour", "latitude", "longitude"), -values)},
                         coords={"hour": np.arange(24), "latitude": [45., 46.],
                                 "longitude": [7., 8.]})
    path = tmp_path / "climate.nc"
    climate.to_netcdf(path)
    out, missing = add_fallback(target(), winds(), card("climatology"), str(path), True)
    assert missing is None
    np.testing.assert_array_equal(out.u100[:, 0, 0], [46., 52.])
    assert out.u100.attrs["source"] == "ERA5 climatology"
    assert out.u100.dims == ("time", "latitude", "longitude")


def test_missing_climatology_winds_fail_explicitly(tmp_path):
    path = tmp_path / "climate.nc"
    xr.Dataset().to_netcdf(path)
    with pytest.raises(ValueError, match="Extend the ERA5 climatology"):
        add_fallback(target(), winds(), card("climatology"), str(path), True)


def test_fallback_does_not_hide_uncovered_grid(tmp_path):
    path = tmp_path / "climate.nc"
    xr.Dataset({v: (("hour", "latitude", "longitude"), np.ones((2, 2, 2)))
                for v in ["u100", "v100"]},
               coords={"hour": [0, 6], "latitude": [0., 1.], "longitude": [7., 8.]}).to_netcdf(path)
    with pytest.raises(ValueError, match="Non-finite u100"):
        add_fallback(target(), winds(), card("climatology"), str(path), True)


def standard_levels():
    return yaml.safe_load((ROOT / "conf/AIUQ-st/v100/pressure_levels.yml").read_text())


def isothermal_column(levels, name):
    levels = np.asarray(levels, dtype="float64")
    z = -RD * 250. * np.log(levels / 1000.)                 # hydrostatic, T = 250 K: linear in log(p)
    ds = xr.Dataset({"z": ((name, "latitude", "longitude"), z[:, None, None].astype("float32")),
                     "t": ((name, "latitude", "longitude"), np.full((levels.size, 1, 1), 250., "float32")),
                     "sp": (("latitude", "longitude"), [[101325.]])},
                    coords={name: levels, "latitude": [45.], "longitude": [7.]})
    ds[name].attrs["units"] = "hPa"
    return ds


def test_levels_between_the_19_of_eerie_are_interpolated_in_log_pressure():
    eerie, required = card("eerie"), standard_levels()
    source = eerie["pressure_levels"]["values"]
    out = check_pressure_levels(isothermal_column(source[::-1], "isobaricInhPa"), eerie, required)
    assert out.level.values.tolist() == required["values"] and out.level.attrs["units"] == "hPa"
    exact = -RD * 250. * np.log(np.asarray(required["values"]) / 1000.)
    np.testing.assert_allclose(out.z.values.ravel(), exact, rtol=1e-5, atol=0.05)
    np.testing.assert_array_equal(out.t.values, 250.)
    assert out.sp.item() == 101325. and "levels_extrapolated_hPa" not in out.attrs
    # Linear in p, as before: about 50 m too high at 775 hPa and 2 km at 2 hPa for this column.
    linear = isothermal_column(source, "level").z.interp(level=[775., 2.]).values.ravel() / G
    assert linear[0] - exact[required["values"].index(775)] / G > 30.
    assert linear[1] - exact[required["values"].index(2)] / G > 1500.


def test_complete_levels_are_only_put_in_the_standard_order():
    required = standard_levels()
    column = isothermal_column(required["values"][::-1], "level")
    out = check_pressure_levels(column, card("era5"), required)
    assert out.level.values.tolist() == required["values"]
    np.testing.assert_array_equal(out.z.values, column.z.values[::-1])
