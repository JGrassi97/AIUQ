"""
Stand-ins for the AI models, to run the real simulation scripts without GPU, network or checkpoints.

``neuralgcm``, ``aurora``, ``aifs`` and ``weathernext`` in this package replace only the packages of a model
(through ``sys.modules``): everything else a script imports is the real code. The stand-in model has the
interface and the checks of the real one as far as the scripts use them, and a trivial forecast:

    field at lead time h  =  field of the initial conditions + h (hours) + an offset set by the ensemble seed

and just h for the fields that are only outputs. The initial conditions follow the same rule (:func:`truth`),
so a correct output file holds ``truth`` at its valid times. A wrong time, variable, level, latitude or
longitude changes the values. Each ``install`` returns a log of what the script passed to the model.

This module has the parts common to all models: the field, the initial conditions and the job configuration
(rendered from ``templates/config.yml``).
"""
import re
import runpy
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNSCRIPTS = ROOT / "runscripts"
if str(RUNSCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUNSCRIPTS))

STANDARD = yaml.safe_load((ROOT / "conf/AIUQ-st/v100/variables.yml").read_text())["data"]
KIND = {spec["short_name"]: spec["type"] for spec in STANDARD.values()}
LEVELS = yaml.safe_load((ROOT / "conf/AIUQ-st/v100/pressure_levels.yml").read_text())["values"]
STATIC = ("orog", "lsm", "slor", "sdor", "slt")

START = np.datetime64("2020-01-01T00:00:00", "ns")            # START_TIME of the runs
HOUR = np.timedelta64(1, "h")
RESOLUTION = 7.5                                              # degrees: 25 x 48 points
ATOL = 0.02                                                   # float32 rounding; one grid step changes more


# The field =============================================================================================

def is_land(lat, lon, margin=0.0):
    """Land of the test planet: the Antarctic and one northern continent. ``margin`` (degrees) widens it."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    antarctic = lat <= -60 + margin
    continent = (lat >= 15 - margin) & (lat <= 60 + margin) & (lon >= 30 - margin) & (lon <= 120 + margin)
    return antarctic | continent


def truth(name, lat, lon, hours=0.0, level=None):
    """Value of the AIUQ-st variable ``name``, ``hours`` after :data:`START`.

    Every variable has its own base value (200 apart: exchanging U and V changes the result). The rest is linear in
    level and latitude and piecewise linear in longitude, without any symmetry, so linear interpolation is
    exact and a flipped or shifted grid shows.
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if name == "lsm":
        return is_land(lat, lon).astype(float)
    base = 100.0 if name == "mwd" else 200.0 * (1 + sorted(KIND).index(name))      # mwd: an angle, below 360
    east = np.where(lon < 90, lon / 9, (360 - lon) / 27)                            # 0 at 0, 10 at 90 deg E
    value = base + lat / 10 + east + (0.0 if level is None else level / 10)
    value = value + (0.0 if name in STATIC else hours)
    return np.where(is_land(lat, lon), np.nan, value) if name == "sst" else value


def hours_since_start(times):
    return (np.asarray(times).astype("datetime64[ns]") - START) / HOUR


def truth_array(name, latitude, longitude, times=None, levels=None, **offsets):
    """:func:`truth` as an array ([time,] [level,] latitude, longitude)."""
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")

    def at(hours):
        if levels is None:
            return truth(name, lat, lon, hours)
        return np.stack([truth(name, lat, lon, hours, level) for level in np.asarray(levels, float)])

    return at(0.0) if times is None else np.stack([at(h) for h in hours_since_start(times)])


# Files read by the scripts ==============================================================================

def write_initial_conditions(path, flip_static=False, ascending=False):
    """Initial conditions as PREPARE_ICS writes them: every AIUQ-st variable at 00 and 06 UTC of the start date.

    ``flip_static``: static fields upside down, as in the ERA5 initial conditions of older versions.
    ``ascending``: latitudes from south to north."""
    latitude = np.arange(90, -90.1, -RESOLUTION)
    longitude = np.arange(0, 360, RESOLUTION)
    times = START + np.array([0, 6]) * HOUR
    data = {}
    for name, kind in KIND.items():
        if name in STATIC:
            values = truth_array(name, latitude, longitude)
            data[name] = (("latitude", "longitude"), values[::-1] if flip_static else values)
        elif kind == "pl":
            data[name] = (("time", "level", "latitude", "longitude"),
                          truth_array(name, latitude, longitude, times, LEVELS))
        elif name == "sot":                      # soil layers 1 and 2: told apart as levels 10 and 20
            values = truth_array(name, latitude, longitude, times, [10, 20])
            data[name] = (("time", "SoilLevel", "latitude", "longitude"), values)
        else:
            data[name] = (("time", "latitude", "longitude"), truth_array(name, latitude, longitude, times))
    ds = xr.Dataset(data, coords={"time": times, "level": LEVELS, "SoilLevel": [1, 2],
                                  "latitude": latitude, "longitude": longitude}).astype("float32")
    if ascending:
        ds = ds.sortby("latitude")
    ds.to_zarr(path, mode="w", zarr_format=2)
    return path


# Running a script ======================================================================================

class Job:
    """A job as Autosubmit runs it: folders, configuration from ``templates/config.yml`` and the call."""

    def __init__(self, root, model, checkpoint, ics, monkeypatch):
        self.root, self.model, self.checkpoint = Path(root), model, checkpoint
        self.monkeypatch = monkeypatch
        self.outputs = self.root / "outputs"
        self.support = self.root / "support"
        self.checkpoint_path = self.support / "models" / model / checkpoint
        self.root.mkdir(parents=True, exist_ok=True)
        if not (self.root / "conf").exists():
            (self.root / "conf").symlink_to(ROOT / "conf")
        self.ics = self.root / "ics"
        if not self.ics.exists():
            self.ics.mkdir()
            (self.ics / "20200101").symlink_to(ics)

    def config(self, end="2020-01-02", member=1, out_vars=("t",), levels="[850, 500]", freq="6-hourly",
               resolution="original", run_type="hindcast", **overrides):
        """Job configuration: the template with its placeholders replaced, then ``overrides``."""
        year, month, day = end.split("-")
        values = {
            "MODEL.NAME": self.model, "MODEL.ICS": "era5", "MODEL.CHECKPOINT_NAME": self.checkpoint,
            "DIRS.INI_DATA_PATH": self.ics, "HPCROOTDIR": self.root, "PATHS.SUPPORT_FOLDER": self.support,
            "SDATE": "20200101", "MEMBER": member, "CHUNK_START_DATE": "20200101",
            "CHUNK_START_YEAR": "2020", "CHUNK_START_MONTH": "01", "CHUNK_START_DAY": "01",
            "CHUNK_END_YEAR": year, "CHUNK_END_MONTH": month, "CHUNK_END_DAY": day,
            "EXPERIMENT.OUT_VARS": list(out_vars), "EXPERIMENT.OUT_FREQ": freq, "EXPERIMENT.OUT_RES": resolution,
            "EXPERIMENT.OUT_LEVS": levels, "EXPERIMENT.RUN_TYPE": run_type, "EXPERIMENT.FORCING_VERSION": "test",
            "EXPERIMENT.OUT_COMPRESSION": "lossless",
        }
        text = re.sub(r"%([A-Z0-9_.]+)%", lambda m: str(values.get(m.group(1), m.group(0))),
                      (ROOT / "templates/config.yml").read_text())
        return {**yaml.safe_load(text), **overrides}

    def run(self, script, config, *arguments):
        """Run ``runscripts/<script>`` as ``python <script> -c <configuration>``."""
        path = self.root / f"config_{script}.yml"
        path.write_text(yaml.safe_dump(config))
        self.monkeypatch.setattr(sys, "argv", [script, "-c", str(path), *map(str, arguments)])
        runpy.run_path(str(RUNSCRIPTS / script), run_name="__main__")

    def files(self, name, member=1):
        return sorted((self.outputs / name / str(member)).glob("*.nc"))

    def output(self, name, member=1):
        """The one output file of a variable, in memory."""
        (path,) = self.files(name, member)
        return read_output(path)


def read_output(path):
    """An output file with its times decoded and the lead time in hours, as a user opens it."""
    with xr.open_dataset(path, decode_timedelta=False) as ds:
        return ds.load()


def assert_output(ds, name, valid_times, reference_time, latitude, longitude, levels=None, offset=0.0,
                  latitude_limits=(-90, 90), atol=ATOL):
    """The file has the expected coordinates and holds ``truth`` + ``offset`` at each valid time.

    ``latitude_limits``: outermost rows of the model grid; regridded rows beyond them repeat its value."""
    valid_times = np.asarray(valid_times).astype("datetime64[ns]")
    np.testing.assert_array_equal(ds.valid_time.values, valid_times)
    assert ds.time.values == np.datetime64(reference_time, "ns")
    np.testing.assert_allclose(ds.step.values, (valid_times - np.datetime64(reference_time, "ns")) / HOUR)
    np.testing.assert_allclose(ds.latitude.values, np.sort(latitude), atol=1e-4)
    np.testing.assert_allclose(ds.longitude.values, longitude, atol=1e-4)
    if levels is not None:
        np.testing.assert_array_equal(ds.level.values, levels)
    expected = truth_array(name, np.clip(ds.latitude.values, *latitude_limits), ds.longitude.values,
                           ds.valid_time.values, None if levels is None else ds.level.values)
    np.testing.assert_allclose(ds[name].values, expected + offset, atol=atol)


def step_times(first, last, start=START):
    """6-hourly times from ``start`` + ``first`` to ``start`` + ``last`` hours, both included."""
    return start + np.arange(first, last + 1, 6) * HOUR


# Fake modules ==========================================================================================

def install_modules(monkeypatch, modules):
    """Put ``{dotted name: {attribute: object}}`` in ``sys.modules``, with the parent packages."""
    created = {}
    for name in sorted(modules):
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            dotted = ".".join(parts[:depth])
            if dotted not in created:
                created[dotted] = module = ModuleType(dotted)
                module.__path__ = []
                monkeypatch.setitem(sys.modules, dotted, module)
                if depth > 1:
                    setattr(created[".".join(parts[:depth - 1])], parts[depth - 1], module)
        vars(created[name]).update(modules[name])
    return created
