"""
ERA5 ocean-wave climatology for initial conditions without wave fields (EERIE AMIP and coupled).

AIFS ENS 2.0 takes eleven ocean-wave inputs (``type: wave`` in AIUQ-st v100): swh, mwd, mwp, cdww, the
significant wave heights of six period bands (h1012 ... h2530) and the model bathymetry wmb. Climate-model
states such as EERIE have none of them. They take the ERA5 climatology of the calendar day: on 5 ERA5 start dates
(December 2026) its fair CRPS against the true ERA5 waves was about 1 % worse on days 1-7 and within 1 % afterwards.

The climatology is precomputed by ``runscripts/build_wave_climatology.py`` (zarr store,
``WAVE_CLIMATOLOGY_DATA`` in templates/config.yml) from ARCO ERA5 1991-2020 on the 0.25 deg grid:

    swh, mwp, cdww       arithmetic mean over the years where the field is defined
    mwd                  circular mean (mean of cos and sin, then the angle)
    h1012 ... h2530      sqrt of the mean band energy H**2; each year's bands are integrated from the ERA5 2D
                         wave spectrum, exactly as the bands of ERA5 ICs (AIUQst_lib.era5_spectra), on every
                         ``band_day_step``-th calendar day; the days in between interpolate the band energy
    wmb                  the ERA5 model bathymetry (constant)

indexed by ``dayofyear`` (day of a leap year: 1 March is always 61; 29 February averages the leap years
only) and ``hour`` (UTC hour of the IC states, 0 and 6).

At IC time (``add_wave_climatology``) the climatology of each IC state is put on the IC grid and masked
with the IC source's own surface: like the ERA5 wave fields in AIUQ ICs, swh, mwd, mwp and the bands are
NaN over land and sea ice (ci > 0.3, the threshold of the ECMWF wave model), cdww and wmb NaN over land
only. Open-water points of the source where the ERA5 climatology is undefined (a different coastline or
ice edge) take the nearest climatological value within ``FILL_DISTANCE`` grid cells, except the period
bands, which are 0 there (no long swell); points farther away (lakes outside the ERA5 wave model, ice-free
seas that ERA5 never saw open) stay NaN, as wherever ERA5 has no wave field.
"""

# Built-in/Generics
import logging
import os

# Third party
import numpy as np
import xarray as xr

# Local
from AIUQst_lib.support_data import align_support_grid
from AIUQst_lib.waves import WAVE_PERIOD_BANDS, cos_sin_to_direction, direction_to_cos_sin, wave_period_bands

BANDS = tuple(WAVE_PERIOD_BANDS)
BULK = ("swh", "mwp", "mwd")                    # NaN over land and sea ice
OCEAN_ONLY = ("cdww", "wmb")                    # NaN over land only (defined over sea ice in ERA5)
CLIMATOLOGY_VARIABLES = ("swh", "mwp", "mwd", "cdww") + BANDS     # (dayofyear, hour, latitude, longitude)
CONSTANT_VARIABLES = ("wmb",)                                     # (latitude, longitude)
ICE_THRESHOLD = 0.3             # sea-ice fraction above which the ECMWF wave model treats a point as ice
FILL_DISTANCE = 4               # grid cells (1 deg at 0.25 deg) over which coastal / ice-edge gaps are filled
SOURCE = "ERA5 wave climatology 1991-2020 of the calendar day and UTC hour"


# ------------------------------------------------------------------------------- calendar

def calendar_day(times) -> np.ndarray:
    """Day of the leap-year calendar (1..366) of each time: 1 March is 61 in every year, 29 February 60."""
    times = np.asarray(times, dtype="datetime64[ns]")
    months = times.astype("datetime64[M]")
    day = (times.astype("datetime64[D]") - months.astype("datetime64[D]")).astype(int) + 1
    month = months.astype(int) % 12 + 1
    starts = np.cumsum([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    return (starts[month - 1] + day).astype(int)


def dates_of_calendar_day(dayofyear: int, hour: int, years) -> list:
    """The times of a leap-year calendar day and UTC hour in the given years (29 February: leap years only)."""
    base = np.datetime64("2000-01-01") + np.timedelta64(int(dayofyear) - 1, "D")
    month_day = str(base)[5:10]
    out = []
    for year in years:
        if month_day == "02-29" and not (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
            continue
        out.append(np.datetime64(f"{year}-{month_day}T{int(hour):02d}:00", "ns"))
    return out


# ------------------------------------------------------------------------------- building

class WaveAccumulator:
    """Running sums of the ERA5 wave samples of one calendar day and hour (float64, NaN-aware)."""

    def __init__(self):
        self.sums, self.counts = {}, {}
        self.samples = 0

    def _add(self, key, values):
        values = np.asarray(values, dtype="float64")
        ok = np.isfinite(values)
        self.sums[key] = self.sums.get(key, 0.0) + np.where(ok, values, 0.0)
        self.counts[key] = self.counts.get(key, 0) + ok.astype("int32")

    def add(self, swh, mwp, mwd, cdww, partitions=None, bands=None):
        """One year's state: bulk fields and the period bands, either given as ``bands`` {name: height} (from the
        2D spectrum, the method of the ERA5 ICs) or derived from the wave partitions [(height, period), ...]
        (numpy arrays); with neither, the band climatology is left out of the result."""
        self._add("swh", swh)
        self._add("mwp", mwp)
        self._add("cdww", cdww)
        cos_mwd, sin_mwd = direction_to_cos_sin(np.asarray(mwd, dtype="float64"))
        self._add("mwd_cos", cos_mwd)
        self._add("mwd_sin", sin_mwd)
        if bands is None and partitions is not None:
            bands = wave_period_bands([(np.asarray(h, "float64"), np.asarray(p, "float64")) for h, p in partitions])
        for name, height in (bands or {}).items():
            self._add("energy_" + name, np.asarray(height, "float64") ** 2)
        self.samples += 1

    def mean(self, key):
        counts = self.counts[key]
        return np.where(counts > 0, self.sums[key] / np.maximum(counts, 1), np.nan)

    def result(self) -> dict:
        """{name: float32 array} of the climatology fields (NaN where no year defines them)."""
        if not self.samples:
            raise ValueError("No sample accumulated")
        out = {name: self.mean(name) for name in ("swh", "mwp", "cdww")}
        out["mwd"] = cos_sin_to_direction(self.mean("mwd_cos"), self.mean("mwd_sin"))
        for name in BANDS:
            if "energy_" + name in self.sums:
                out[name] = np.sqrt(self.mean("energy_" + name))
        return {name: values.astype("float32") for name, values in out.items()}


# ------------------------------------------------------------------------------- filling

def nearest_fill(values: np.ndarray, valid: np.ndarray, max_distance: float | None = None):
    """Fill the invalid points of a (latitude, longitude) field with the nearest valid value.

    Longitude is periodic. Returns ``(filled, reachable)``: ``filled`` has a value everywhere a valid point
    lies within ``max_distance`` grid cells (NaN elsewhere), ``reachable`` says where.
    """
    from scipy.ndimage import distance_transform_edt

    max_distance = FILL_DISTANCE if max_distance is None else max_distance
    values = np.asarray(values)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        return np.full(values.shape, np.nan, dtype=values.dtype), np.zeros(values.shape, dtype=bool)
    pad = int(np.ceil(max_distance)) + 1
    pad = min(pad, values.shape[1])
    wrapped_valid = np.concatenate([valid[:, -pad:], valid, valid[:, :pad]], axis=1)
    wrapped_values = np.concatenate([values[:, -pad:], values, values[:, :pad]], axis=1)
    distance, (rows, cols) = distance_transform_edt(~wrapped_valid, return_indices=True)
    filled = wrapped_values[rows, cols][:, pad:-pad]
    reachable = (distance <= max_distance)[:, pad:-pad]
    return np.where(reachable, filled, np.nan).astype(values.dtype), reachable


def surface_masks(selected: xr.Dataset, ice_threshold: float = ICE_THRESHOLD):
    """(ocean, open_water) boolean (time, latitude, longitude) masks of the IC source.

    Ocean is where the source defines its SST (the ocean of its own surface; the land-sea mask < 0.5 when the
    SST has no missing values); open water is ocean without sea ice above ``ice_threshold``.
    """
    template = selected["sst"] if "sst" in selected else None
    if template is not None and bool(template.isnull().any()):
        ocean = template.notnull()
    elif "lsm" in selected:
        ocean = selected["lsm"] < 0.5
        if template is not None:
            ocean = ocean & template.notnull()
    else:
        raise ValueError("Neither a masked SST nor a land-sea mask in the initial conditions: "
                         "cannot place the climatological wave fields")
    if "time" not in ocean.dims:
        ocean = ocean.expand_dims(time=selected["time"])
    ice = selected["ci"].fillna(0.0) > ice_threshold if "ci" in selected else xr.zeros_like(ocean)
    open_water = ocean & ~ice
    dims = ("time", "latitude", "longitude")
    return ocean.transpose(*dims), open_water.transpose(*dims)


def _to_ic_grid(values: np.ndarray, reference: xr.DataArray, selected: xr.Dataset) -> np.ndarray:
    """A (latitude, longitude) array on the climatology grid -> the IC grid (no interpolation on the same grid)."""
    da = reference.copy(data=values)
    da = da.assign_coords(longitude=da["longitude"] % 360)
    lat, lon = selected["latitude"].values, selected["longitude"].values
    if (np.isin(lat, da["latitude"].values).all() and np.isin(lon % 360, da["longitude"].values).all()):
        return da.sel(latitude=lat, longitude=lon % 360).transpose("latitude", "longitude").values
    return align_support_grid(da.to_dataset(name="v"), selected)["v"].transpose("latitude", "longitude").values


def climatology_on_ic_grid(climatology: xr.Dataset, selected: xr.Dataset, names) -> dict:
    """{name: (filled, valid, reachable)} (time, latitude, longitude) arrays on the IC grid.

    ``filled``: the climatology with coastal / ice-edge gaps filled (``nearest_fill``); ``valid``: where the
    climatology itself is defined; ``reachable``: where ``filled`` has a value.
    """
    times = selected["time"].values
    days, hours = calendar_day(times), selected["time"].dt.hour.values
    absent = sorted(set(int(h) for h in hours) - set(int(h) for h in climatology["hour"].values))
    if absent:
        raise ValueError(f"The wave climatology has no UTC hour {absent} (hours: "
                         f"{climatology['hour'].values.tolist()}); rebuild it with these hours")
    out = {name: ([], [], []) for name in names}
    for day, hour in zip(days, hours):
        state = climatology[list(names)]
        state = state.sel(dayofyear=int(day), hour=int(hour)) if "dayofyear" in state.dims else state
        state = state.load()
        for name in names:                          # constant variables (wmb) have no calendar dimensions
            da = state[name].transpose("latitude", "longitude")
            native = da.values.astype("float32")
            valid = np.isfinite(native)
            if name == "mwd":                       # fill and interpolate the direction as cos/sin
                cos_mwd, sin_mwd = direction_to_cos_sin(native)
                cos_mwd, reachable = nearest_fill(cos_mwd, valid)
                sin_mwd, _ = nearest_fill(sin_mwd, valid)
                cos_mwd = _to_ic_grid(np.nan_to_num(cos_mwd), da, selected)
                sin_mwd = _to_ic_grid(np.nan_to_num(sin_mwd), da, selected)
                filled = cos_sin_to_direction(cos_mwd, sin_mwd)
            else:
                filled, reachable = nearest_fill(native, valid)
                filled = _to_ic_grid(np.nan_to_num(filled), da, selected)
            on_grid_valid = _to_ic_grid(valid.astype("float32"), da, selected) >= 0.5
            on_grid_reachable = _to_ic_grid(reachable.astype("float32"), da, selected) >= 0.5
            out[name][0].append(filled.astype("float32"))
            out[name][1].append(on_grid_valid)
            out[name][2].append(on_grid_reachable)
    return {name: tuple(np.stack(parts) for parts in arrays) for name, arrays in out.items()}


def mask_wave_field(name: str, filled, valid, reachable, ocean, open_water) -> np.ndarray:
    """Apply the IC source's surface to one climatological field (arrays of the same shape)."""
    if name in OCEAN_ONLY:
        return np.where(ocean & reachable, filled, np.nan).astype("float32")
    if name in BANDS:           # no long swell where the climatology is undefined but the source has open water
        return np.where(open_water & reachable, np.where(valid, filled, 0.0), np.nan).astype("float32")
    return np.where(open_water & reachable, filled, np.nan).astype("float32")


def open_wave_climatology(path: str) -> xr.Dataset:
    if os.path.isdir(path):
        return xr.open_zarr(path, chunks=None)
    return xr.open_dataset(path)


def add_wave_climatology(selected: xr.Dataset, missing: dict | None, path: str | None,
                         reason: str | None = None, ice_threshold: float = ICE_THRESHOLD) -> tuple:
    """Fill the ocean-wave variables of ``missing`` ({code: standard spec}) from the ERA5 wave climatology.

    Returns the dataset with the wave fields and the still-missing variables (or None). Without a climatology
    file the wave variables stay missing (they are optional in the standard) with a warning.
    """
    if not missing:
        return selected, missing
    wanted = {code: spec for code, spec in missing.items() if spec.get("type") == "wave"}
    if not wanted:
        return selected, missing
    if not path or not os.path.exists(path):
        logging.warning(f"No ERA5 wave climatology at {path!r} (WAVE_CLIMATOLOGY_DATA): the ocean-wave fields "
                        "are left out of the ICs, so AIFS ENS 2.0 cannot start from them. Build it with "
                        "runscripts/build_wave_climatology.py.")
        return selected, missing
    ocean, open_water = surface_masks(selected, ice_threshold)
    ocean, open_water = ocean.values, open_water.values
    with open_wave_climatology(path) as climatology:
        if climatology.attrs.get("complete") not in (True, "true", 1):
            raise ValueError(f"The wave climatology {path} is incomplete (attribute 'complete' not set): "
                             "finish runscripts/build_wave_climatology.py first")
        names = [spec["short_name"] for spec in wanted.values() if spec["short_name"] in climatology]
        lacking = sorted(spec["short_name"] for spec in wanted.values() if spec["short_name"] not in climatology)
        if lacking:
            logging.warning(f"Wave climatology {path} has no {lacking}")
        fields = climatology_on_ic_grid(climatology, selected, names)
        info = {key: climatology.attrs.get(key) for key in ("years", "source", "hours")}
    dims = ("time", "latitude", "longitude")
    coords = {"time": selected["time"], "latitude": selected["latitude"], "longitude": selected["longitude"]}
    done = set()
    for code, spec in wanted.items():
        name = spec["short_name"]
        if name not in fields:
            continue
        filled, valid, reachable = fields[name]
        values = mask_wave_field(name, filled, valid, reachable, ocean, open_water)
        da = xr.DataArray(values, dims=dims, coords=coords)
        da.attrs.update(long_name=spec["long_name"], units=spec["units"], source=SOURCE,
                        climatology_file=os.path.basename(os.path.normpath(path)),
                        climatology_years=str(info.get("years") or "1991-2020"))
        if reason:
            da.attrs["fallback_reason"] = reason
        selected[name] = da
        done.add(code)
        wet = ocean if name in OCEAN_ONLY else open_water
        gaps = wet & ~valid
        logging.info(f"{name}: climatological on {int(np.isfinite(values).sum())} points; "
                     f"{int((gaps & reachable).sum())} open-water points filled from the nearest climatology"
                     f"{' (bands: 0)' if name in BANDS else ''}, {int((wet & ~reachable).sum())} too far, NaN")
    remaining = {code: spec for code, spec in missing.items() if code not in done}
    logging.info(f"Ocean-wave fields from the ERA5 climatology: {sorted(wanted[c]['short_name'] for c in done)}")
    return selected, remaining or None
