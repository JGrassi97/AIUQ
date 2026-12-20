"""
Initial conditions from the EERIE coupled simulations of IFS-FESOM2-SR, read from DKRZ's km-scale cloud.

AIUQ models need two states, START_TIME 00 and 06 UTC, on the 0.25 deg grid and the 37 standard pressure
levels. IFS-FESOM2-SR (AWI, IFS CY48R1 Tco1279 coupled to FESOM2) publishes 6-hourly instantaneous output
interpolated to 0.25 deg: upper air on 19 levels (1-1000 hPa), surface fields and soil layers, for
``hist-1950`` (6-hourly from 1970) and ``highres-future-ssp245`` (2015-2099), three members.

The service is public (no account). Each data chunk of its /kerchunk endpoint is one GRIB2 message of the
original output, so only the messages of the two states are fetched (268, ~550 MB) and decoded with
ecCodes; the time axis of every collection is read once, looked up for the two instants and checked
against the validity date of each message. At most ``max_parallel`` requests run at once (the service
answers HTTP 429 beyond 60 simultaneous requests per dataset), with back-off on 429 and 5xx.

Every standard variable is published except the constant fields, 100 m wind, cloud water and the ocean
waves: surface geopotential and land-sea mask come from the constant fields of the EERIE IFS AMIP Tco1279
simulation, slt/sdor/slor from the static file and u100/v100/clwc/ciwc from the ERA5 climatology, as for
the other IC sources. The ocean-wave fields that AIFS ENS 2.0 needs come from the ERA5 wave climatology of
the calendar day (WAVE_CLIMATOLOGY_DATA), masked with the simulation's own land and sea ice
(AIUQst_lib/wave_climatology.py).

Data: IFS-FESOM2-SR EERIE simulations, AWI; licence CC BY 4.0 in the dataset metadata (CC BY-NC-SA 4.0 in
the WDCC archive entry). https://easy.gems.dkrz.de/simulations/EERIE/eerie_data-access_online.html
"""

# Built-in/Generics
import json
import logging
import os
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

# Third party
import numpy as np
import xarray as xr

# Local
from AIUQst_lib.cards import read_ic_card, read_std_version
from AIUQst_lib.functions import parse_arguments, read_config
from AIUQst_lib.pressure_levels import to_standard_levels
from AIUQst_lib.support_data import add_fallback
from AIUQst_lib.wave_climatology import add_wave_climatology
from AIUQst_lib.variables import (define_ics_mappers, drop_optional_missing, optional_variables,
                                  variables_of_type)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

USER_AGENT = "AIUQ-eerie-fesom/1.0"
FALLBACK_REASON = "Not published by IFS-FESOM2-SR (EERIE)"
WAVE_REASON = "IFS-FESOM2-SR (EERIE) publishes no ocean-wave fields"
IC_HOURS = (0, 6)                                   # the two states, hours after START_TIME
RETRY_STATUS = {429, 500, 502, 503, 504}
# The 0.25 deg grid of the 'gr025' collections (GRIB regular_ll, north to south, from 0 deg east).
NLAT, NLON = 721, 1440
LATITUDES = np.linspace(90.0, -90.0, NLAT)
LONGITUDES = np.arange(NLON) * 0.25


class NotAvailable(LookupError):
    """The requested experiment, member, collection or time does not exist on the service."""


# --------------------------------------------------------------------------------------
# Experiment, member, times
# --------------------------------------------------------------------------------------

def _setting(config: dict, key: str) -> Optional[str]:
    """A config value, or None when Autosubmit left it empty or unresolved (%VAR%)."""
    value = str(config.get(key) or "").strip()
    return None if not value or value.startswith("%") else value


def experiment_for(start_time: str, dkrz: dict, override: Optional[str] = None) -> str:
    """'historical' up to dkrz['historical_until'], then the scenario; an override may be an alias."""
    if override:
        name = dkrz.get("experiment_aliases", {}).get(override, override)
        if name not in (dkrz["historical"], dkrz["scenario"]):
            raise ValueError(f"Unknown IFS-FESOM2-SR experiment '{override}': use {dkrz['historical']} or "
                             f"{dkrz['scenario']} (aliases: {sorted(dkrz.get('experiment_aliases', {}))})")
        return name
    until = datetime.strptime(str(dkrz["historical_until"]), "%Y-%m-%d")
    return dkrz["historical"] if datetime.strptime(start_time, "%Y-%m-%d") <= until else dkrz["scenario"]


def member_label(dkrz: dict, member: Optional[str] = None) -> Tuple[str, str]:
    """(member, label of the member in the dataset ids), e.g. ('r1i1p1f1', 'v20240304')."""
    member = member or dkrz["member"]
    if member not in dkrz["members"]:
        raise ValueError(f"Unknown IFS-FESOM2-SR member '{member}': use one of {sorted(dkrz['members'])}")
    return member, dkrz["members"][member]


def dataset_id(dkrz: dict, experiment: str, label: str, collection: str) -> str:
    return f"{dkrz['source_id']}.{experiment}.{label}.{collection}"


def ic_times(start_time: str) -> np.ndarray:
    start = np.datetime64(start_time, "s")
    return start + np.array(IC_HOURS) * np.timedelta64(1, "h")


# --------------------------------------------------------------------------------------
# HTTP access with back-off
# --------------------------------------------------------------------------------------

class Client:
    """GET over HTTP with retries: back-off on 429/5xx and connection errors (Retry-After honoured),
    NotAvailable on 404. One requests session per thread."""

    def __init__(self, base_url: str, timeout: int = 120, retries: int = 6, sleep: Callable = time.sleep):
        self.base_url = base_url.rstrip("/")
        self.timeout, self.retries, self.sleep = timeout, retries, sleep
        self._local = threading.local()
        self._lock = threading.Lock()
        self.requests = 0

    def _session(self):
        import requests
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers["User-Agent"] = USER_AGENT
        return self._local.session

    def get(self, path: str) -> bytes:
        import requests
        url = f"{self.base_url}/{path}"
        for attempt in range(self.retries):
            delay = min(2.0 ** attempt, 60.0) + random.uniform(0.0, 1.0)
            try:
                with self._lock:
                    self.requests += 1
                response = self._session().get(url, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as err:
                logging.warning(f"{url}: {err} (attempt {attempt + 1}/{self.retries})")
            else:
                if response.status_code == 200:
                    return response.content
                if response.status_code == 404:
                    raise NotAvailable(f"Not on the service: {url}")
                if response.status_code not in RETRY_STATUS:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
                logging.warning(f"{url}: HTTP {response.status_code}, retrying in {delay:.0f} s "
                                f"(attempt {attempt + 1}/{self.retries})")
            if attempt < self.retries - 1:
                self.sleep(delay)
        raise RuntimeError(f"No answer from {url} after {self.retries} attempts")


# --------------------------------------------------------------------------------------
# Metadata (kerchunk, zarr v2) and coordinate arrays
# --------------------------------------------------------------------------------------

def _decode_chunk(raw: bytes, zarray: dict) -> np.ndarray:
    import numcodecs
    for codec in ([zarray["compressor"]] if zarray.get("compressor") else []):
        raw = numcodecs.get_codec(codec).decode(raw)
    data = np.frombuffer(bytes(raw), dtype=np.dtype(zarray["dtype"]))
    for codec in reversed(zarray.get("filters") or []):
        data = np.asarray(numcodecs.get_codec(codec).decode(data))
    return data


def read_array(client: Client, dataset: str, meta: dict, name: str) -> np.ndarray:
    """A small one-dimensional array (time, level) of a kerchunk dataset, padding of the last chunk removed."""
    zarray = meta[f"{name}/.zarray"]
    (size,), (chunk,) = zarray["shape"], zarray["chunks"]
    parts = [_decode_chunk(client.get(f"{dataset}/kerchunk/{name}/{i}"), zarray)
             for i in range(-(-size // chunk))]
    return np.concatenate(parts)[:size]


_UNITS = {"seconds": "s", "minutes": "m", "hours": "h", "days": "D"}


def decode_time(values: np.ndarray, attrs: dict, fill_value=None) -> np.ndarray:
    """CF time ('<unit> since <date>', standard calendar) -> datetime64[s]; fill values are dropped (NaT)."""
    calendar = str(attrs.get("calendar", "standard")).lower()
    if calendar not in ("standard", "gregorian", "proleptic_gregorian"):
        raise ValueError(f"Unsupported calendar {calendar}")
    match = re.match(r"\s*(\w+)\s+since\s+(\S+)(?:[ T](\S+))?", str(attrs["units"]))
    if not match or match.group(1) not in _UNITS:
        raise ValueError(f"Unsupported time units '{attrs['units']}'")
    reference = np.datetime64(match.group(2) + ("T" + match.group(3) if match.group(3) else ""), "s")
    values = np.asarray(values)
    valid = np.ones(values.shape, bool) if fill_value is None else values != fill_value
    out = np.full(values.shape, np.datetime64("NaT", "s"), dtype="datetime64[s]")
    out[valid] = reference + values[valid].astype("int64").astype(f"timedelta64[{_UNITS[match.group(1)]}]")
    return out


class Collection:
    """One dataset of the service: its consolidated metadata, time axis and levels (cached on disk)."""

    def __init__(self, client: Client, dataset: str, cache_dir: Optional[str] = None):
        self.client, self.dataset, self.cache_dir = client, dataset, cache_dir
        cached = self._load_cache()
        if cached is None:
            try:
                raw = json.loads(client.get(f"{dataset}/kerchunk/.zmetadata"))
            except NotAvailable as err:
                raise NotAvailable(f"Dataset {dataset} is not on the km-scale cloud") from err
            meta = raw["metadata"]
            zarray, zattrs = meta["time/.zarray"], meta["time/.zattrs"]
            times = decode_time(read_array(client, dataset, meta, "time"), zattrs, zarray.get("fill_value"))
            levels = read_array(client, dataset, meta, "level") if "level/.zarray" in meta else None
            cached = {"meta": meta, "times": times, "levels": levels}
            self._save_cache(cached)
        self.meta, self.times, self.levels = cached["meta"], cached["times"], cached["levels"]

    # Finished simulations: their metadata never change, so one read serves every start date.
    def _cache_path(self) -> Optional[str]:
        return os.path.join(self.cache_dir, self.dataset) if self.cache_dir else None

    def _load_cache(self) -> Optional[dict]:
        path = self._cache_path()
        if not path or not os.path.isfile(os.path.join(path, "axes.npz")):
            return None
        try:
            with open(os.path.join(path, "zmetadata.json")) as f:
                meta = json.load(f)
            axes = np.load(os.path.join(path, "axes.npz"))
            levels = axes["levels"] if axes["levels"].size else None
            return {"meta": meta, "times": axes["times"], "levels": levels}
        except (OSError, ValueError, KeyError) as err:
            logging.warning(f"Ignoring the unreadable metadata cache {path}: {err}")
            return None

    def _save_cache(self, cached: dict) -> None:
        path = self._cache_path()
        if not path:
            return
        os.makedirs(path, exist_ok=True)
        suffix = f".{os.getpid()}.tmp"
        with open(os.path.join(path, "zmetadata.json" + suffix), "w") as f:
            json.dump(cached["meta"], f)
        levels = cached["levels"] if cached["levels"] is not None else np.array([], "int64")
        with open(os.path.join(path, "axes.npz" + suffix), "wb") as f:
            np.savez(f, times=cached["times"], levels=levels)
        os.replace(os.path.join(path, "zmetadata.json" + suffix), os.path.join(path, "zmetadata.json"))
        os.replace(os.path.join(path, "axes.npz" + suffix), os.path.join(path, "axes.npz"))

    def coverage(self) -> str:
        valid = self.times[~np.isnat(self.times)]
        return f"{valid.min()} - {valid.max()}" if valid.size else "no time step"

    def time_index(self, when: np.datetime64) -> int:
        found = np.flatnonzero(self.times == when.astype("datetime64[s]"))
        if not found.size:
            raise NotAvailable(f"{self.dataset} has no state at {when} (6-hourly coverage {self.coverage()})")
        return int(found[0])

    def level_index(self, level: int) -> int:
        found = np.flatnonzero(np.asarray(self.levels) == level)
        if not found.size:
            raise NotAvailable(f"{self.dataset} has no level {level} (levels {list(self.levels)})")
        return int(found[0])

    def chunk_path(self, variable: str, time_index: int, level_index: Optional[int] = None) -> str:
        """Path of the chunk holding one field (one GRIB message: chunks of one time and one level)."""
        if f"{variable}/.zarray" not in self.meta:
            raise NotAvailable(f"{self.dataset} has no variable '{variable}'")
        zarray, dims = self.meta[f"{variable}/.zarray"], self.meta[f"{variable}/.zattrs"]["_ARRAY_DIMENSIONS"]
        index = {"time": time_index, "level": level_index, "value": 0}
        if set(dims) - set(index) or any(c != 1 for d, c in zip(dims, zarray["chunks"]) if d != "value"):
            raise ValueError(f"Unexpected layout of {self.dataset}/{variable}: dims {dims}, "
                             f"chunks {zarray['chunks']}")
        separator = zarray.get("dimension_separator", ".")
        return f"{self.dataset}/kerchunk/{variable}/" + separator.join(str(index[d]) for d in dims)


# --------------------------------------------------------------------------------------
# GRIB messages
# --------------------------------------------------------------------------------------

def decode_message(raw: bytes, valid_time: Optional[np.datetime64] = None,
                   level: Optional[int] = None) -> np.ndarray:
    """One GRIB message -> (721, 1440) float32 on the 0.25 deg grid (north to south), NaN where missing.

    Checks the grid, the validity time and the level against what was requested.
    """
    import eccodes
    handle = eccodes.codes_new_from_message(raw)
    try:
        get = lambda key: eccodes.codes_get(handle, key)    # noqa: E731
        grid = (get("gridType"), get("Ni"), get("Nj"), get("latitudeOfFirstGridPointInDegrees"),
                get("longitudeOfFirstGridPointInDegrees"), get("jScansPositively"), get("iScansNegatively"))
        if grid != ("regular_ll", NLON, NLAT, 90.0, 0.0, 0, 0):
            raise ValueError(f"Unexpected grid of {get('shortName')}: {grid}")
        if valid_time is not None:
            found = datetime.strptime(f"{get('validityDate')}{get('validityTime'):04d}", "%Y%m%d%H%M")
            if np.datetime64(found, "s") != valid_time.astype("datetime64[s]"):
                raise ValueError(f"{get('shortName')}: message valid at {found}, expected {valid_time}")
        if level is not None and int(get("level")) != int(level):
            raise ValueError(f"{get('shortName')}: message on level {get('level')}, expected {level}")
        values = eccodes.codes_get_values(handle).astype("float32")
        if get("bitmapPresent"):
            values[values == get("missingValue")] = np.nan
    finally:
        eccodes.codes_release(handle)
    return values.reshape(NLAT, NLON)


# --------------------------------------------------------------------------------------
# Requests and assembly
# --------------------------------------------------------------------------------------

def field_requests(ic_card: dict, standard_variables: dict) -> Dict[str, Dict[str, Optional[List[int]]]]:
    """{collection key: {param: levels (None: single level)}} of every field needed."""
    out: Dict[str, Dict[str, Optional[List[int]]]] = {}
    for code, spec in ic_card["variables"].items():
        if code not in standard_variables:
            continue
        key = spec["collection"]
        if key == "pl":
            levels = [int(p) for p in ic_card["pressure_levels"]["values"]]
        elif key == "soil":
            levels = [int(spec["soil_level"])] if "soil_level" in spec else [int(s) for s in ic_card["soil_levels"]]
        else:
            levels = None
        params = out.setdefault(key, {})
        if levels is None:
            params[spec["param"]] = None
        else:
            params[spec["param"]] = sorted(set(params.get(spec["param"]) or []) | set(levels))
    return out


def read_fields(collections: Dict[str, Collection], wanted: dict, times: np.ndarray,
                max_parallel: int = 4) -> Dict[Tuple[str, str, Optional[int]], np.ndarray]:
    """{(collection key, param, level): (time, lat, lon) float32} of every requested field."""
    jobs = []
    for key, params in wanted.items():
        collection = collections[key]
        time_index = [collection.time_index(t) for t in times]
        for param, levels in params.items():
            for level in (levels if levels is not None else [None]):
                level_index = None if level is None else collection.level_index(level)
                for t, it in zip(times, time_index):
                    jobs.append((key, param, level, t, collection.chunk_path(param, it, level_index)))
    logging.info(f"Fetching {len(jobs)} GRIB messages, {max_parallel} at a time")

    def fetch(job):
        key, param, level, t, path = job
        return decode_message(collections[key].client.get(path), t, level)

    started = time.time()
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        arrays = list(pool.map(fetch, jobs))
    logging.info(f"Fetched {len(jobs)} messages in {time.time() - started:.0f} s")
    out: Dict[Tuple[str, str, Optional[int]], List[np.ndarray]] = {}
    for (key, param, level, _, _), values in zip(jobs, arrays):
        out.setdefault((key, param, level), []).append(values)
    return {k: np.stack(v) for k, v in out.items()}


def native_dataset(fields: dict, ic_card: dict, standard_variables: dict, times: np.ndarray) -> xr.Dataset:
    """The fields as an xarray Dataset with the IC names of the card (upper air on its 19 levels)."""
    coords = {"time": times.astype("datetime64[ns]"), "latitude": LATITUDES, "longitude": LONGITUDES}
    plevels = [int(p) for p in ic_card["pressure_levels"]["values"]]
    data = {}
    for code, spec in ic_card["variables"].items():
        if code not in standard_variables:
            continue
        key, param = spec["collection"], spec["param"]
        if key == "pl":
            values = np.stack([fields[(key, param, p)] for p in plevels], axis=1)
            data[spec["name"]] = xr.DataArray(values, dims=("time", "level", "latitude", "longitude"),
                                              coords={**coords, "level": plevels})
        elif key == "soil" and "soil_level" not in spec:
            layers = [int(s) for s in ic_card["soil_levels"]]
            values = np.stack([fields[(key, param, s)] for s in layers], axis=1)
            data[spec["name"]] = xr.DataArray(values, dims=("time", "SoilLevel", "latitude", "longitude"),
                                              coords={**coords, "SoilLevel": np.array(layers, "int64")})
        else:
            level = int(spec["soil_level"]) if key == "soil" else None
            data[spec["name"]] = xr.DataArray(fields[(key, param, level)],
                                              dims=("time", "latitude", "longitude"), coords=coords)
    return xr.Dataset(data)


def read_static_fields(client: Client, ic_card: dict) -> Dict[str, np.ndarray]:
    """{IC name: (lat, lon)} of the constant fields that replace those of the static file (orog, lsm)."""
    spec = ic_card["static_fields"]
    try:
        meta = json.loads(client.get(f"{spec['dataset']}/kerchunk/.zmetadata"))["metadata"]
    except NotAvailable as err:
        raise NotAvailable(f"Constant fields {spec['dataset']} are not on the km-scale cloud") from err
    out = {}
    for name, param in spec["variables"].items():
        zarray = meta[f"{param}/.zarray"]
        if zarray["shape"] != [NLAT * NLON] or zarray["chunks"] != [NLAT * NLON]:
            raise ValueError(f"Unexpected layout of {spec['dataset']}/{param}: {zarray['shape']}")
        out[name] = decode_message(client.get(f"{spec['dataset']}/kerchunk/{param}/0"))
    return out


def prepare_initial_conditions(dataset: xr.Dataset, config: dict, ic_card: dict, standard_dict: dict,
                               static_fields: Optional[Dict[str, np.ndarray]] = None) -> xr.Dataset:
    standard_variables = standard_dict["variables"]["data"]
    names, rename, long_names, units, missing = define_ics_mappers(ic_card["variables"], standard_variables)

    for name in ("swvl1", "swvl2"):                     # ~-1e-38 at a few points
        if name in dataset:
            dataset[name] = dataset[name].clip(min=0.0)
    selected = dataset[list(names.values())].rename(rename)
    selected["level"].attrs["units"] = standard_dict["pressure_levels"]["units"]["valid"]
    selected = to_standard_levels(selected, standard_dict["pressure_levels"]["values"])
    for name in long_names:                 # set directly: the decoded GRIB fields carry no attributes
        selected[name].attrs.update(long_name=long_names[name], units=units[name])

    for card_name, key, climatology in [("static", "STATIC_DATA", False),
                                        ("climatology", "CLIMATOLOGY_DATA", True)]:
        selected, missing = add_fallback(selected, missing, read_ic_card(config["HPCROOTDIR"], card_name),
                                         config[key], climatology, reason=FALLBACK_REASON)
    required = sorted(code for code, spec in (missing or {}).items() if not spec.get("optional"))
    if required:
        raise ValueError(f"No IFS-FESOM2-SR/static/climatology source for variable IDs: {required}")

    # Constant fields of the IFS Tco1279 AMIP simulation instead of those of the static file.
    source = f"EERIE IFS AMIP Tco1279 constant fields ({ic_card['static_fields']['dataset']})"
    for name, values in (static_fields or {}).items():
        if name not in selected:
            raise ValueError(f"Constant field '{name}' replaces nothing in the initial conditions")
        da = selected[name]
        horizontal = da.dims[-2:]
        if horizontal != ("latitude", "longitude") or da.shape[-2:] != values.shape:
            raise ValueError(f"Constant field '{name}' does not match the grid of the initial conditions")
        selected[name] = da.copy(data=np.broadcast_to(values, da.shape).astype(da.dtype))
        selected[name].attrs.update(source=source)

    # Ocean waves (AIFS ENS 2.0): ERA5 climatology of the calendar day, on the simulation's land and sea ice.
    selected, missing = add_wave_climatology(selected, missing, config.get("WAVE_CLIMATOLOGY_DATA"),
                                             reason=WAVE_REASON)
    drop_optional_missing(missing, standard_variables)

    # Masked by construction: sst and ci over land, the wave fields over land and sea ice (or everywhere when
    # there is no wave climatology).
    allowed_nan = {"sst", "ci"} | variables_of_type(standard_variables, "wave")
    for name, da in selected.data_vars.items():
        if name not in allowed_nan and not bool(np.isfinite(da).all()):
            raise ValueError(f"Non-finite values in IFS-FESOM2-SR initial conditions: {name}")
    return selected.transpose("time", "level", ..., "latitude", "longitude")


def wave_attributes(selected: xr.Dataset, standard_variables: dict) -> dict:
    waves = sorted(variables_of_type(standard_variables, "wave") & set(selected.data_vars))
    if not waves:
        return {}
    return {"wave_fields": ("ERA5 climatology 1991-2020 of the calendar day and UTC hour, masked with the "
                            f"IFS-FESOM2-SR land and sea ice: {' '.join(waves)}")}


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def check_existing(output: str, ic_card: dict, standard: dict, experiment: str, member: str) -> bool:
    if not (os.path.isdir(output) and os.listdir(output)):
        return False
    with xr.open_zarr(output) as existing:
        variables = standard["variables"]["data"]
        optional = optional_variables(variables)
        expected = {v["short_name"] for code, v in variables.items() if code not in optional}
        same = (existing.attrs.get("ic_name") == ic_card["ic_name"]
                and existing.attrs.get("eerie_experiment") == experiment
                and existing.attrs.get("eerie_member") == member)
        if not same or not expected.issubset(existing.data_vars):
            raise ValueError(f"Existing ICs at {output} do not match {ic_card['ic_name']} {experiment} {member}; "
                             "use a new INI_DATA_PATH or explicitly remove the old ICs.")
    print(f"Output already exists at {output}, skipping download.")
    return True


def main() -> None:
    args = parse_arguments()
    config = read_config(args.config)
    output = config["INI_DATA_PATH"]
    ic_card = read_ic_card(config["HPCROOTDIR"], config["IC_NAME"])
    standard = read_std_version(config["HPCROOTDIR"], config["STD_VERSION"])
    standard_variables = standard["variables"]["data"]

    dkrz = ic_card["dkrz"]
    member, label = member_label(dkrz, _setting(config, "IC_MEMBER"))
    experiment = experiment_for(config["START_TIME"], dkrz, _setting(config, "IC_EXPERIMENT"))
    if check_existing(output, ic_card, standard, experiment, member):
        return
    times = ic_times(config["START_TIME"])
    logging.info(f"IFS-FESOM2-SR {experiment} {member}: states at {[str(t) for t in times]}")

    client = Client(dkrz["base_url"], dkrz.get("timeout", 120), dkrz.get("retries", 6))
    # Shared by the start dates of the experiment: the metadata are read once.
    cache_dir = os.path.join(config["HPCROOTDIR"], "ics_temp", "eerie-fesom-metadata")
    wanted = field_requests(ic_card, standard_variables)
    collections = {key: Collection(client, dataset_id(dkrz, experiment, label, ic_card["collections"][key]),
                                   cache_dir)
                   for key in wanted}
    fields = read_fields(collections, wanted, times, int(dkrz.get("max_parallel", 4)))
    static_fields = read_static_fields(client, ic_card)
    dataset = native_dataset(fields, ic_card, standard_variables, times)
    del fields
    selected = prepare_initial_conditions(dataset, config, ic_card, standard, static_fields)
    selected.attrs.update(
        source=f"IFS-FESOM2-SR EERIE {experiment} {member} (DKRZ km-scale cloud)",
        ic_name=ic_card["ic_name"],
        eerie_source_id=dkrz["source_id"],
        eerie_experiment=experiment,
        eerie_member=member,
        eerie_datasets=sorted(c.dataset for c in collections.values()) + [ic_card["static_fields"]["dataset"]],
        fallback_source="static support data (slt, sdor, slor); ERA5 climatology (u100, v100, clwc, ciwc)",
        **wave_attributes(selected, standard_variables),
        licence="CC BY 4.0 in the dataset metadata (AWI); CC BY-NC-SA 4.0 in the WDCC archive entry",
    )
    logging.info(f"{client.requests} HTTP requests")

    # A failed write must not appear to be a complete set of initial conditions.
    temporary = output + ".partial"
    shutil.rmtree(temporary, ignore_errors=True)
    selected.chunk({"time": 1}).to_zarr(temporary, mode="w", zarr_format=2)
    os.replace(temporary, output)
    print(f"Wrote IFS-FESOM2-SR {experiment} {member} initial conditions to {output}")


if __name__ == "__main__":
    main()
