"""Stand-in for ``neuralgcm`` and ``dinosaur`` (interfaces as in neuralgcm/legacy/api.py, dinosaur/xarray_utils.py)."""
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

from . import install_modules

# Model grid: nodes of the initial-condition grid, so the regridding to it is exact.
LATITUDES = np.arange(-75, 76, 15.0)
LONGITUDES = np.arange(0, 360, 30.0)
LEVELS = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 550,
                   600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000])
INPUTS = ("geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity",
          "specific_cloud_liquid_water_content", "specific_cloud_ice_water_content")
FORCINGS = ("sea_ice_cover", "sea_surface_temperature")
SEED_OFFSET = 0.25                               # added to every field, times the seed


class Interrupted(RuntimeError):
    """The job was killed (``fail_at_unroll``)."""


@dataclass
class Log:
    checkpoint: object = None
    inputs: dict = None                          # the arguments of encode
    encode_forcings: dict = None
    seeds: list = field(default_factory=list)
    unrolls: list = field(default_factory=list)  # (first hour since the epoch, steps)
    used_forcings: list = field(default_factory=list)   # (hour since the epoch, {name: field}) of each step
    fail_at_unroll: int | None = None            # raise at this call (0: the first)


class Grid:
    """``spherical_harmonic.Grid``: coordinates in radians."""

    def __init__(self, latitude_nodes, longitude_nodes, latitude_spacing="gauss", longitude_offset=0.0):
        step = 180 / latitude_nodes
        latitudes = {"equiangular_with_poles": np.linspace(-90, 90, latitude_nodes),
                     "equiangular": np.arange(latitude_nodes) * step - 90 + step / 2}[latitude_spacing]
        self.latitudes = np.deg2rad(latitudes)
        self.longitudes = longitude_offset + np.arange(longitude_nodes) * 2 * np.pi / longitude_nodes


class ModelGrid:
    latitudes, longitudes = np.deg2rad(LATITUDES), np.deg2rad(LONGITUDES)


class ConservativeRegridder:
    def __init__(self, source_grid, target_grid, skipna=False):
        self.source_grid, self.target_grid, self.skipna = source_grid, target_grid, skipna


def infer_latitude_spacing(latitude):
    latitude = np.asarray(latitude)
    if not np.allclose(np.diff(latitude), latitude[1] - latitude[0]):
        return "gauss"
    return "equiangular_with_poles" if np.isclose(latitude.max(), 90) else "equiangular"


def infer_longitude_offset(longitude):
    return float(np.asarray(longitude)[0]) * np.pi / 180


def regrid(data, regridder):
    """Linear instead of conservative. Like the original: ascending latitudes, coordinates checked against
    the source grid, result with dimensions (..., longitude, latitude)."""
    data = data.sortby("latitude")
    for name in ("latitude", "longitude"):
        source = np.rad2deg(getattr(regridder.source_grid, f"{name}s"))
        if source.shape != data[name].shape or abs(source - data[name].values).max() > 1e-3:
            raise ValueError(f"inconsistent {name} between data and source grid")
    target = regridder.target_grid
    data = data.interp(latitude=np.rad2deg(target.latitudes), longitude=np.rad2deg(target.longitudes))
    return data.transpose(..., "longitude", "latitude")


def fill_nan_with_nearest(data):
    def fill(array):
        if not {"latitude", "longitude"} <= set(array.dims) or not array.isnull().any():
            return array
        stacked = array.stack(point=("longitude", "latitude"))
        points = np.stack([stacked.longitude.values, stacked.latitude.values], axis=1)
        good = stacked.notnull().all([d for d in stacked.dims if d != "point"]).values
        nearest = np.flatnonzero(good)[((points[:, None] - points[good][None]) ** 2).sum(-1).argmin(1)]
        values = np.where(good, stacked.values, stacked.values[..., nearest])
        return array.copy(data=values.reshape(array.shape))

    return data.map(fill)


def _hours(times):
    return np.asarray(times).astype("datetime64[s]").astype("i8") / 3600


class PressureLevelModel:
    log = None                                   # set by install

    @classmethod
    def from_checkpoint(cls, checkpoint):
        cls.log.checkpoint = checkpoint
        return cls()

    class data_coords:
        horizontal = ModelGrid

    def _from_xarray(self, data, names, dims):
        for name in names:
            if name not in data:
                raise ValueError(f"expected variable {name} not found")
            if set(data[name].dims) - {"time"} != set(dims):
                raise ValueError(f"expected variable {name} to have dims {dims}, got {data[name].dims}")
        if not (np.allclose(data.latitude, LATITUDES) and np.allclose(data.longitude, LONGITUDES)):
            raise ValueError("coordinate mismatch")
        if "level" in dims and not np.allclose(data.level, LEVELS):
            raise ValueError("pressure level coordinate mismatch")
        arrays = {name: data[name].transpose(..., *dims).values for name in names}
        return {**arrays, "sim_time": _hours(data.time.values)}

    def inputs_from_xarray(self, data):
        return self._from_xarray(data, INPUTS, ("level", "longitude", "latitude"))

    def forcings_from_xarray(self, data):
        return self._from_xarray(data, FORCINGS, ("longitude", "latitude"))

    def encode(self, inputs, forcings, rng_key=None):
        self.log.inputs, self.log.encode_forcings = inputs, forcings
        self.log.seeds.append(rng_key)
        return {"fields": {name: inputs[name] + SEED_OFFSET * rng_key for name in INPUTS},
                "start": float(inputs["sim_time"]), "sim_time": float(inputs["sim_time"])}

    def unroll(self, state, forcings, *, steps, timedelta, start_with_input=False):
        if len(self.log.unrolls) == self.log.fail_at_unroll:
            raise Interrupted
        self.log.unrolls.append((state["sim_time"], steps))
        step = timedelta / np.timedelta64(1, "h")
        hours = state["sim_time"] + (np.arange(steps) + (0 if start_with_input else 1)) * step
        for hour in hours:
            nearest = int(np.round(np.interp(hour, forcings["sim_time"], np.arange(forcings["sim_time"].size))))
            self.log.used_forcings.append((hour, {name: forcings[name][nearest] for name in FORCINGS}))
        lead = (hours - state["start"])[:, None, None, None]
        predictions = {name: values[None] + lead for name, values in state["fields"].items()}
        # Surface diagnostics have a vertical dimension of length 1. The running total grows by 1 per hour.
        surface = np.ones((steps, 1, LONGITUDES.size, LATITUDES.size))
        predictions["precipitation_cumulative_mean"] = surface * lead
        predictions["evaporation"] = surface * lead
        predictions["sim_time"] = hours
        return {**state, "sim_time": state["sim_time"] + steps * step}, predictions

    def data_to_xarray(self, data, times):
        arrays = {}
        for name, values in data.items():
            if name == "sim_time":
                arrays[name] = ("time", values)
            else:
                vertical = "surface" if values.shape[1] == 1 else "level"
                arrays[name] = (("time", vertical, "longitude", "latitude"), values.astype("float32"))
        return xr.Dataset(arrays, coords={"time": times, "level": LEVELS, "longitude": LONGITUDES,
                                          "latitude": LATITUDES})


def install(monkeypatch, fail_at_unroll=None):
    """Replace ``neuralgcm`` and ``dinosaur``; returns the :class:`Log` of the model."""
    log = Log(fail_at_unroll=fail_at_unroll)
    model = type("PressureLevelModel", (PressureLevelModel,), {"log": log})
    install_modules(monkeypatch, {
        "neuralgcm": {"PressureLevelModel": model},
        "dinosaur.horizontal_interpolation": {"ConservativeRegridder": ConservativeRegridder},
        "dinosaur.spherical_harmonic": {"Grid": Grid},
        "dinosaur.xarray_utils": {"infer_latitude_spacing": infer_latitude_spacing,
                                  "infer_longitude_offset": infer_longitude_offset,
                                  "regrid": regrid, "fill_nan_with_nearest": fill_nan_with_nearest},
    })
    return log
