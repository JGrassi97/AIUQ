"""
Helpers shared by the IC retrieval scripts to merge static/climatological support data
and to reason about the latitude orientation of the stored fields.
"""

# Third party
import numpy as np
import xarray as xr

# Local
from AIUQst_lib.variables import define_ics_mappers, reassign_long_names_units


def align_support_grid(dataset: xr.Dataset, selected: xr.Dataset) -> xr.Dataset:
    """Align coordinates by value; never attach a new grid to unchanged data."""
    dataset = dataset.assign_coords(longitude=dataset.longitude % 360).sortby("longitude")
    # Periodic extension avoids NaNs around the Greenwich meridian.
    if dataset.longitude.size > 1 and float(dataset.longitude[-1] - dataset.longitude[0]) > 350:
        left = dataset.isel(longitude=[-1]).assign_coords(longitude=[float(dataset.longitude[-1]) - 360])
        right = dataset.isel(longitude=[0]).assign_coords(longitude=[float(dataset.longitude[0]) + 360])
        dataset = xr.concat([left, dataset, right], dim="longitude")
    return dataset.interp(latitude=selected.latitude, longitude=selected.longitude)


def select_climatology(climatology: xr.Dataset, times: xr.DataArray) -> xr.Dataset:
    """Fields of the climatology at the calendar month (or day) and UTC hour of each of ``times``, in memory.

    ``climatology`` has an ``hour`` dimension and may have ``month`` or ``dayofyear``. Only the selected fields are
    read: one time after the other, because selecting them all at once makes xarray build index arrays as large as
    the result.
    """
    if "hour" not in climatology.dims:
        raise ValueError("The ERA5 climatology must have an 'hour' dimension (UTC).")
    axes = [name for name in ("month", "dayofyear", "hour") if name in climatology.dims]
    unlabelled = [name for name in axes if name not in climatology.coords]
    if unlabelled:
        raise ValueError(f"The ERA5 climatology has no coordinate values for {unlabelled}.")
    fields = [climatology.sel({name: int(getattr(when.dt, name)) for name in axes}).drop_vars(axes).load()
              for when in times]
    return xr.concat(fields, dim="time").assign_coords(time=times.values)


def add_fallback(selected: xr.Dataset, missing: dict | None, card: dict,
                 path: str, climatology: bool = False,
                 reason: str | None = None) -> tuple:
    """Fill the variables in ``missing`` from the static or climatology support file.

    Returns the merged dataset and the variables that are still missing (or None).
    """
    if not missing:
        return selected, None
    names, rename, long_names, units, remaining = define_ics_mappers(card["variables"], missing)
    if not names:
        return selected, remaining
    with xr.open_dataset(path) as source:
        absent = set(names.values()) - set(source.data_vars)
        if absent:
            hint = " Build the ERA5 climatology with runscripts/build_climatology.py." if climatology else ""
            raise ValueError(f"Missing fallback variables {sorted(absent)} in {path}.{hint}")
        fallback = source[list(names.values())].rename(rename)
        fallback = select_climatology(fallback, selected.time) if climatology else fallback.load()
    fallback = align_support_grid(fallback, selected)
    fallback = reassign_long_names_units(fallback, long_names, units)
    for var in fallback.data_vars:
        fallback[var].attrs["source"] = "ERA5 climatology" if climatology else "static support data"
        if climatology and reason:
            fallback[var].attrs["fallback_reason"] = reason
        if var in {"u100", "v100"} and not bool(np.isfinite(fallback[var]).all()):
            raise ValueError(f"Non-finite {var} in ERA5 climatology after grid alignment: {path}")
    return xr.merge([selected, fallback], join="exact", compat="no_conflicts"), remaining


def static_fields_flipped(dataset: xr.Dataset, mask: str = "lsm") -> bool:
    """True when the static fields are stored upside down with respect to their latitudes.

    The ERA5 retrieval attaches the (south-to-north) static file to the (north-to-south)
    IC grid by overwriting the coordinates, which flips the data; EERIE and the ECMWF
    analysis align by value. The land-sea mask tells them apart: the southernmost row
    (Antarctica) must be land and the northernmost (Arctic Ocean) sea.
    """
    lsm = dataset[mask]
    south = float(lsm.sel(latitude=lsm.latitude.min()).mean())
    north = float(lsm.sel(latitude=lsm.latitude.max()).mean())
    if south > 0.5 and north < 0.5:
        return False
    if south < 0.5 and north > 0.5:
        return True
    raise ValueError(f"Cannot infer latitude orientation from '{mask}' "
                     f"(mean at south pole {south:.2f}, north pole {north:.2f}).")
