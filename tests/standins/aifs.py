"""Stand-in for ``anemoi.inference`` (Checkpoint, SimpleRunner), ``earthkit.regrid`` and the ``cdo`` commands of
``templates/postprocess_aifs.sh``."""
import sys
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import xarray as xr

from . import install_modules

# The N320 grid has 542080 points on 640 latitudes. The stand-in has as many points, on as many latitudes
# from north to south, but the same number of longitudes on each: not the real positions.
N_LATITUDES, N_LONGITUDES = 640, 847
ROWS = 90 - (np.arange(N_LATITUDES) + 0.5) * 180 / N_LATITUDES
COLUMNS = np.arange(N_LONGITUDES) * 360 / N_LONGITUDES
LATITUDES = np.repeat(ROWS, N_LONGITUDES)
LONGITUDES = np.tile(COLUMNS, N_LATITUDES)

# Metadata of the stand-in checkpoints: a few fields of each kind, with the categories anemoi reports.
CATEGORIES = {
    "z": ["constant", "forcing"], "lsm": ["constant", "forcing"], "insolation": ["computed", "forcing"],
    "2t": ["prognostic"], "10u": ["prognostic"], "10v": ["prognostic"], "stl2": ["prognostic"],
    "u_850": ["prognostic"], "v_850": ["prognostic"], "u_500": ["prognostic"], "v_500": ["prognostic"],
    "tp": ["diagnostic", "accumulation"], "100u": ["diagnostic"],
}
CATEGORIES_V2 = {
    "z": ["constant", "forcing"], "lsm": ["constant", "forcing"], "z_500": ["prognostic"], "swvl1": ["prognostic"],
    "sd": ["prognostic"], "swh": ["prognostic"], "cos_mwd": ["prognostic"], "sin_mwd": ["prognostic"],
}


@dataclass
class Log:
    interpolations: int = 0
    device: str = None
    options: dict = field(default_factory=dict)
    input_state: dict = None
    lead_time: object = None


def interpolate(values, in_grid=None, out_grid=None, method="linear"):
    """0.25 deg -> N320, linear, for a global grid of any resolution that starts at 90 N, 0 E (the scanning
    order that ``{"grid": (0.25, 0.25)}`` stands for): the tests use a coarser grid."""
    assert tuple(in_grid["grid"]) == (0.25, 0.25) and out_grid == {"grid": "N320"} and method == "linear"
    n_lat, n_lon = values.shape
    if n_lon != 2 * (n_lat - 1):
        raise ValueError(f"not a global regular grid with both poles: {values.shape}")
    y = (90 - ROWS) / 180 * (n_lat - 1)
    x = COLUMNS / 360 * n_lon
    y0, x0 = y.astype(int), x.astype(int)
    wy, wx = (y - y0)[:, None], x - x0
    east = (x0 + 1) % n_lon
    north = values[y0][:, x0] * (1 - wx) + values[y0][:, east] * wx
    south = values[y0 + 1][:, x0] * (1 - wx) + values[y0 + 1][:, east] * wx
    return (north * (1 - wy) + south * wy).ravel()


def _categories(path):
    return CATEGORIES_V2 if "2.0" in str(path) else CATEGORIES


class Checkpoint:
    def __init__(self, path):
        self.path = path

    def variable_categories(self):
        return _categories(self.path)


class SimpleRunner:
    log = None                                   # set by install

    def __init__(self, checkpoint, device=None, **options):
        self.log.device, self.log.options = device, options
        self.categories = _categories(checkpoint)

    def run(self, *, input_state, lead_time):
        """States 6, 12, ... ``lead_time`` hours after ``input_state["date"]``, from its last time.

        Like the original, it reuses one state dictionary, whose fields are views of one array."""
        self.log.input_state, self.log.lead_time = input_state, lead_time
        fields = input_state["fields"]
        needed = {name for name, kinds in self.categories.items() if not {"computed", "diagnostic"} & set(kinds)}
        if set(fields) != needed:
            raise ValueError(f"wrong input fields: missing {needed - set(fields)}, unknown {set(fields) - needed}")
        for name, values in fields.items():
            if values.shape != (2, LATITUDES.size):
                raise ValueError(f"'{name}': expected (2, {LATITUDES.size}) values, got {values.shape}")
        names = [name for name, kinds in self.categories.items() if {"prognostic", "diagnostic"} & set(kinds)]
        output = np.empty((LATITUDES.size, len(names)), dtype=np.float32)
        state = {"latitudes": LATITUDES, "longitudes": LONGITUDES, "fields": {}}
        for lead in range(6, int(lead_time) + 1, 6):
            for i, name in enumerate(names):
                if name.startswith(("cos_", "sin_")):        # an angle: it turns by 1 degree per hour
                    angle = np.arctan2(fields["sin_" + name[4:]][-1], fields["cos_" + name[4:]][-1]) + np.deg2rad(lead)
                    output[:, i] = np.cos(angle) if name.startswith("cos_") else np.sin(angle)
                else:
                    output[:, i] = lead + (fields[name][-1] if name in fields else 0)
                state["fields"][name] = output[:, i]
            state["date"] = input_state["date"] + timedelta(hours=lead)
            yield state


def cdo(source, target, variable, resolution=None):
    """``cdo setgrid,<N320 description> [remapdis,<regular grid>]``: the values and the names of the time and level
    dimensions stay, the scalar initial time and the lead times are lost."""
    with xr.open_dataset(source) as ds:
        data = ds[variable].load()
    data = data.drop_vars([name for name in data.coords if name not in ("valid_time", "level")])
    if resolution is None:
        result = data.rename(points="ncells").assign_coords(lat=("ncells", LATITUDES), lon=("ncells", LONGITUDES))
    else:
        lead = data.dims[:-1]
        grid = xr.DataArray(data.values.reshape(*data.shape[:-1], N_LATITUDES, N_LONGITUDES),
                            dims=(*lead, "lat", "lon"),
                            coords={**{d: data[d] for d in lead if d in data.coords}, "lat": ROWS, "lon": COLUMNS})
        # nearest instead of the four nearest: half a cell (0.2 deg) at most
        result = grid.sel(lat=np.arange(-90, 90.1, resolution), lon=np.arange(0, 360, resolution), method="nearest")
        result = result.assign_coords(lat=np.arange(-90, 90.1, resolution), lon=np.arange(0, 360, resolution))
    result.to_dataset(name=variable).to_netcdf(target)


def install(monkeypatch):
    """Replace ``anemoi`` and ``earthkit.regrid``; returns the :class:`Log` of the model."""
    log = Log()

    def counted(*args, **kwargs):
        log.interpolations += 1
        return interpolate(*args, **kwargs)

    install_modules(monkeypatch, {
        "anemoi.inference.checkpoint": {"Checkpoint": Checkpoint},
        "anemoi.inference.runners.simple": {"SimpleRunner": type("SimpleRunner", (SimpleRunner,), {"log": log})},
        "earthkit.regrid": {"interpolate": counted},
    })
    # sim_aifs.py imports it, and it imports earthkit.regrid: do not keep the copy bound to this stand-in.
    monkeypatch.delitem(sys.modules, "postprocess_aifs", raising=False)
    return log
