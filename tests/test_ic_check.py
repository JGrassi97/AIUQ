"""Initial conditions must be the state they claim to be: GRIB identity and the lead-0 check against a store."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runscripts"))
from AIUQst_lib.ic_check import ICCheckError, check_against_store, verify_messages  # noqa: E402
from AIUQst_lib.output import RunInfo, ics_provenance  # noqa: E402

SOURCE = {"class": "ed", "expver": "0002", "realization": 1}
DAY = "1991-01-01"


def messages(**over):
    base = {"class": "ed", "experimentVersionNumber": "0002", "realization": 1, "dataDate": 19910101,
            "shortName": "t", "file": "output_pl.grib"}
    return [{**base, "dataTime": time, **over} for time in (0, 600)]


def test_grib_messages_of_the_requested_source_pass():
    assert verify_messages(messages(), SOURCE, DAY, (0, 6)) == 2


@pytest.mark.parametrize("over, text", [
    ({"experimentVersionNumber": "0001"}, "expver=0001"),            # the 9 km single-member run
    ({"realization": 2}, "realization=2"),
    ({"dataDate": 19910102}, "date=19910102"),
    ({"class": "od"}, "class=od"),
])
def test_grib_messages_of_another_source_fail(over, text):
    with pytest.raises(ICCheckError, match=text):
        verify_messages(messages(**over), SOURCE, DAY, (0, 6))


def test_grib_messages_must_cover_both_times():
    with pytest.raises(ICCheckError, match="cover times"):
        verify_messages(messages()[:1], SOURCE, DAY, (0, 6))
    with pytest.raises(ICCheckError, match="returned nothing"):
        verify_messages([], SOURCE, DAY, (0, 6))


# ------------------------------------------------------------------------------------------ lead-0 check
def member_field(member, day=0):
    """Independent weather per member and day: about 3.2 K mean absolute difference between any two."""
    rng = np.random.default_rng(100 * member + day)
    return 270 + 2.8 * rng.standard_normal((181, 360))


@pytest.fixture()
def store(tmp_path):
    """Three members, January 1991, in the layout of the EERIE store (daily means on 1 degree, south to north)."""
    days = np.arange("1991-01-01", "1991-01-04", dtype="datetime64[D]").astype("datetime64[ns]")
    for member in (1, 2, 3):
        folder = tmp_path / "t" / f"r{member:02d}"
        folder.mkdir(parents=True)
        values = np.stack([member_field(member, d) for d in range(len(days))])[:, None]
        xr.Dataset({"t": (("valid_time", "level", "latitude", "longitude"), values.astype("f4"))},
                   coords={"valid_time": days, "level": [850], "latitude": np.arange(-90., 91.),
                           "longitude": np.arange(0., 360.)},
                   attrs={"source": "EERIE IFS Tco399 L137 AMIP historical 10-member ensemble, ECMWF MARS "
                                    "class=ed expver=0002 stream=clte (daily means)"}
                   ).to_netcdf(folder / f"eerie-t-r{member:02d}-1991-01.nc")
    return str(tmp_path)


def initial_field(member, noise=1.0):
    """An instantaneous state of ``member`` on the IC grid (north to south): its daily mean plus about 0.8 K."""
    rng = np.random.default_rng(7)
    values = member_field(member) + noise * rng.standard_normal((181, 360))
    field = xr.DataArray(values, dims=("latitude", "longitude"),
                         coords={"latitude": np.arange(-90., 91.), "longitude": np.arange(0., 360.)})
    return field.sortby("latitude", ascending=False)


def test_lead0_check_passes_for_the_source_member(store):
    result = check_against_store(initial_field(1), store, SOURCE, DAY)
    assert result.startswith("passed: t850 MAE 0.") and "r01" in result and "other members" in result


def test_lead0_check_fails_with_the_state_of_another_member(store):
    # Initial conditions of member 2 handed over as member 1: valid fields, wrong state.
    with pytest.raises(ICCheckError, match="source member r01"):
        check_against_store(initial_field(2), store, SOURCE, DAY)
    # ... and they pass when the source says member 2.
    assert check_against_store(initial_field(2), store, {**SOURCE, "realization": 2}, DAY).startswith("passed")


def test_lead0_check_fails_when_another_member_is_closer_even_below_the_limit(store):
    with pytest.raises(ICCheckError, match="lower for r02"):
        check_against_store(initial_field(2), store, SOURCE, DAY, max_mae=10.0)


def test_lead0_check_fails_with_an_independent_state(store):
    with pytest.raises(ICCheckError, match="above the limit"):
        check_against_store(initial_field(9), store, SOURCE, DAY)


def test_lead0_check_says_when_it_cannot_run(store, tmp_path):
    field = initial_field(1)
    assert check_against_store(field, "", SOURCE, DAY).startswith("not run: no store")
    assert check_against_store(field, str(tmp_path / "nowhere"), SOURCE, DAY).startswith("not run: store")
    assert "1995-06 of member r01 is not in" in check_against_store(field, store, SOURCE, "1995-06-01")
    assert "member r07" in check_against_store(field, store, {**SOURCE, "realization": 7}, DAY)
    other = check_against_store(field, store, {**SOURCE, "expver": "0001"}, DAY)
    assert other.startswith("not run") and "a different simulation" in other


# ------------------------------------------------------------------------------------------ metadata
def test_outputs_carry_the_source_recorded_in_the_initial_conditions(tmp_path):
    ics = tmp_path / "ics" / "19910101"
    ics.mkdir(parents=True)
    (ics / ".zattrs").write_text(json.dumps({
        "source": "EERIE", "eerie_expver": "0002", "aiuq_ics_class": "ed", "aiuq_ics_expver": "0002",
        "aiuq_ics_realization": "1", "aiuq_ics_experiment": "0002", "aiuq_ics_member": "1",
        "aiuq_ics_date": "1991-01-01", "aiuq_ics_time": "00:00 and 06:00 UTC, instantaneous",
        "aiuq_ics_check": "passed: t850 MAE 0.95 against r01"}))
    assert set(ics_provenance(str(ics))) == {"aiuq_ics_class", "aiuq_ics_expver", "aiuq_ics_realization",
                                             "aiuq_ics_experiment", "aiuq_ics_member", "aiuq_ics_date",
                                             "aiuq_ics_time", "aiuq_ics_check"}
    assert ics_provenance(str(tmp_path / "missing")) == {}
    config = {"MODEL_NAME": "neuralgcm", "IC_NAME": "eerie", "RNG_KEY": 1, "IC_EXPERIMENT": "%MODEL.ICS_EXPERIMENT%",
              "INI_DATA_PATH": str(tmp_path / "ics" / "19910121"), "ICS_PROVENANCE_PATH": str(ics)}
    attrs = RunInfo.from_config(config).global_attributes("Temperature", "{}")
    assert (attrs["aiuq_ics_class"], attrs["aiuq_ics_expver"], attrs["aiuq_ics_realization"]) == ("ed", "0002", "1")
    assert attrs["aiuq_ics_date"] == "1991-01-01" and attrs["aiuq_ics_time"].startswith("00:00 and 06:00 UTC")
    assert attrs["aiuq_ics_experiment"] == "0002" and attrs["aiuq_ics_check"].startswith("passed")
    # Without the attributes (other IC sources, older initial conditions) nothing is invented.
    plain = RunInfo.from_config({"MODEL_NAME": "neuralgcm", "IC_NAME": "era5"}).global_attributes("Temperature", "{}")
    assert not [k for k in plain if k.startswith("aiuq_ics_")]
