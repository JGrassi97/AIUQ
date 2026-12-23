"""
Author: Jacopo Grassi
Institution: Politecnico di Torino
Email: jacopo.grassi@polito.it

Created: 2025-01-12
Last modified: 2026-12-23

Description:
Initial conditions from the EERIE IFS AMIP historical simulations in the ECMWF MARS archive (class=ed,
stream=clte): instantaneous states at 00 and 06 UTC of the start date, 19 pressure levels, 0.25 degrees.

The archive holds two simulations, told apart by expver: 0002 is the 10-member ensemble at Tco399 (28 km),
0001 a single member at Tco1279 (9 km) with the same SST and sea ice but independent weather. The source is
set by the IC card (expver, realization) and can be changed per experiment with MODEL.ICS_EXPERIMENT (expver)
and MODEL.ICS_MEMBER (realization). The source, date and times are written in the initial conditions
(attributes aiuq_ics_*) and from there in every output file. Before the initial conditions are written:
every GRIB message must carry the requested class, expver, realization, date and time, and the state must be
close to the same member of a store of daily means of the simulation, when one is configured (lead-0 check,
AIUQst_lib/ic_check.py).
"""

# Built-in/Generics
import os 
from typing import Dict, List, Tuple, Set
from concurrent.futures import ThreadPoolExecutor

# Third party
import xarray as xr
import numpy as np
import cfgrib
from ecmwfapi import ECMWFDataServer

# Local
from AIUQst_lib.functions import parse_arguments, read_config
from AIUQst_lib.pressure_levels import check_pressure_levels
from AIUQst_lib.cards import read_ic_card, read_std_version
from AIUQst_lib.variables import (reassign_long_names_units, define_ics_mappers, drop_optional_missing,
                                  optional_variables, variables_of_type)
from AIUQst_lib.support_data import add_fallback, align_support_grid  # noqa: F401 (re-exported)
from AIUQst_lib.wave_climatology import add_wave_climatology
from AIUQst_lib.ic_check import check_against_store, check_grib_source

_FALLBACK_REASON = "Not archived in the EERIE AMIP simulations"
_WAVE_REASON = "EERIE has no ocean-wave fields"

# MARS has problems if 2m variables (167, 168) are requested together with other sfc variables.
# Here we define the codes to be requested separately.
_SFC_SEPARATE_2M_CODES: Set[int] = {167, 168}  # 2t, 2d

_MARS_CLASS = "ed"
_IC_HOURS = (0, 6)


def _setting(config: dict, key: str) -> str | None:
    """A config value, or None when Autosubmit left it empty or unresolved (%VAR%)."""
    value = str(config.get(key) or "").strip()
    return None if not value or value.startswith("%") else value


def ic_source(ic_card: dict, config: dict | None = None) -> dict:
    """Simulation and member the initial conditions are read from.

    The card gives the default (expver, realization); MODEL.ICS_EXPERIMENT and MODEL.ICS_MEMBER of the
    experiment (IC_EXPERIMENT, IC_MEMBER in the job configuration) replace them. A member may be written
    1, r1 or r01. Unknown combinations are refused: MARS would answer with an empty or partial retrieval.
    """
    config = config or {}
    expver = str(_setting(config, "IC_EXPERIMENT") or ic_card["expver"]).strip().zfill(4)
    member = str(_setting(config, "IC_MEMBER") or ic_card.get("realization", 1)).strip().lower()
    if not member.lstrip("r").isdigit():
        raise ValueError(f"EERIE member '{member}' is not a realization number (1, r1, r01, ...).")
    realization = int(member.lstrip("r"))
    known = {str(k).zfill(4): v for k, v in (ic_card.get("experiments") or {}).items()}
    if known:
        if expver not in known:
            raise ValueError(f"Unknown EERIE expver '{expver}': the card lists {sorted(known)}.")
        if realization not in known[expver]["realizations"]:
            raise ValueError(f"EERIE expver {expver} has no realization {realization}: "
                             f"{known[expver]['realizations']}.")
    return {"class": _MARS_CLASS, "expver": expver, "realization": realization,
            "description": known.get(expver, {}).get("description", "")}


def source_attributes(source: dict, start_date: str) -> dict:
    """Where the initial conditions come from, as global attributes (copied to every output file)."""
    summary = (f"ECMWF MARS class={source['class']} stream=clte type=fc expver={source['expver']} "
               f"realization={source['realization']}")
    if source.get("description"):
        summary += f" ({source['description']})"
    return {
        "aiuq_ics_source": summary,
        "aiuq_ics_class": source["class"],
        "aiuq_ics_expver": source["expver"],
        "aiuq_ics_realization": str(source["realization"]),
        "aiuq_ics_experiment": source["expver"],
        "aiuq_ics_member": str(source["realization"]),
        "aiuq_ics_date": str(start_date)[:10],
        "aiuq_ics_time": " and ".join(f"{h:02d}:00" for h in _IC_HOURS) + " UTC, instantaneous",
    }


def build_base_request(start_date: str, grid: str, expver: str = "0002", realization: int = 1) -> dict:
    return {
        "activity": "cmip6",
        "class": _MARS_CLASS,
        "dataset": "research",
        "date": f"{start_date}",
        "experiment": "hist",
        "expver": str(expver).zfill(4),
        "generation": "1",
        "grid": grid,
        "model": "ifs",
        "realization": str(int(realization)),
        "resolution": "high",
        "stream": "clte",
        "time": "/".join(f"{h:02d}:00:00" for h in _IC_HOURS),
        "type": "fc",
    }

def _dedupe_preserve_order(vals: List[int]) -> List[int]:
    seen = set()
    out: List[int] = []
    for v in vals:
        v = int(v)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out

def _params_to_str(params: List[int]) -> str:
    return "/".join(str(int(p)) for p in params)
    
def build_request(base: dict, var_type: str, params: List[int]) -> dict:

    req = dict(base)
    req["levtype"] = var_type
    req["param"] = _params_to_str(params)

    req.pop("levelist", None)

    if var_type == "pl":
        req["levelist"] = "1/5/10/20/30/50/70/100/150/200/250/300/400/500/600/700/850/925/1000"

    if var_type == "sol":
        req["levelist"] = "1/2"

    return req

def _split_sfc_separate_2m(vars_to_take_mars: Dict[str, List[int]]) -> Tuple[Dict[str, List[int]], List[int]]:
    out = {k: list(v) for k, v in vars_to_take_mars.items()}
    sfc = [int(x) for x in out.get("sfc", [])]

    params_2m = [p for p in sfc if p in _SFC_SEPARATE_2M_CODES]
    if params_2m:
        out["sfc"] = [p for p in sfc if p not in _SFC_SEPARATE_2M_CODES]

    return out, _dedupe_preserve_order(params_2m)

def retrieve_ecmwf(request: dict, target_path: str) -> None:
    request = dict(request)
    request["target"] = target_path
    server = ECMWFDataServer()
    server.retrieve(request)

def download_datasets(
    start_date: str,
    temp_dir: str,
    vars_to_take_mars: Dict[str, List[int]],
    grid: str,
    expver: str = "0002",
    area: str | None = None,
    realization: int = 1,
) -> Dict[str, str]:
    os.makedirs(temp_dir, exist_ok=True)

    base = build_base_request(start_date, grid, expver, realization)
    if area:
        base["area"] = area
    outputs: Dict[str, str] = {}

    vars_main, params_2m = _split_sfc_separate_2m(vars_to_take_mars)

    with ThreadPoolExecutor(max_workers=5) as ex:
        futures = []

        for var_type, params in vars_main.items():
            if not params:
                continue

            out_path = os.path.join(temp_dir, f"output_{var_type}.grib")
            req = build_request(base, var_type, _dedupe_preserve_order(params))
            futures.append((var_type, out_path, ex.submit(retrieve_ecmwf, req, out_path)))

        if params_2m:
            out_path_2m = os.path.join(temp_dir, "output_sfc_2m.grib")
            req_2m = build_request(base, "sfc", params_2m)
            futures.append(("sfc_2m", out_path_2m, ex.submit(retrieve_ecmwf, req_2m, out_path_2m)))

        for key, out_path, fut in futures:
            fut.result()
            outputs[key] = out_path

    return outputs




def open_and_prepare_datasets(grib_paths: Dict[str, str]) -> xr.Dataset:
    """Read all GRIB hypercubes, including the distinct 2 m/10 m/soil types."""
    datasets = []
    for path in grib_paths.values():
        for ds in cfgrib.open_datasets(path, backend_kwargs={"indexpath": ""}):
            # Only retain spatial, pressure and soil coordinates before merging.
            ds = ds.drop_vars([
                c for c in ds.coords
                if c not in {"time", "latitude", "longitude", "isobaricInhPa", "soilLayer"}
            ])
            datasets.append(ds)
    return xr.merge(datasets, join="exact", compat="no_conflicts")


def mars_variables(ic_card: dict, standard_variables: dict) -> dict:
    """Map AIUQ variable IDs to archive IDs (soil moisture uses GRIB2 260199)."""
    result = {}
    for code, spec in ic_card["variables"].items():
        if code in standard_variables:
            params = result.setdefault(spec["levtype"], [])
            param = spec.get("mars_param", code)
            if param not in params:
                params.append(param)
    return result


def normalize_soil(dataset: xr.Dataset, ic_card: dict) -> xr.Dataset:
    """Expose the first two soil moisture layers under the standard's separate IDs."""
    for spec in ic_card["variables"].values():
        if "soil_level" in spec:
            dataset[spec["name"]] = dataset["vsw"].sel(soilLayer=spec["soil_level"], drop=True)
    return dataset


def lead0_check(dataset: xr.Dataset, ic_card: dict, config: dict, source: dict) -> str:
    """Compare the retrieved state with the source member of the store of daily means (IC_CHECK.STORE).

    Returns the text recorded in the initial conditions; raises ICCheckError when the state is another one.
    """
    check = ic_card.get("check") or {}
    variable, level = check.get("variable", "t"), check.get("level", 850)
    start = np.datetime64(config["START_TIME"], "ns")
    times = start + np.array(_IC_HOURS) * np.timedelta64(1, "h")
    field = dataset[variable].sel(isobaricInhPa=level, time=times).mean("time")
    result = check_against_store(
        field, _setting(config, "IC_CHECK_STORE"), source, config["START_TIME"], variable=variable, level=level,
        max_mae=float(_setting(config, "IC_CHECK_MAX_MAE") or check.get("max_mae", 2.0)),
    )
    print(("WARNING: lead-0 check " if result.startswith("not run") else "Lead-0 check ") + result, flush=True)
    return result


def prepare_initial_conditions(dataset: xr.Dataset, config: dict, ic_card: dict,
                               standard_dict: dict, source: dict | None = None) -> xr.Dataset:
    source = source or ic_source(ic_card, config)
    standard_variables = standard_dict["variables"]["data"]
    names, rename, long_names, units, missing = define_ics_mappers(ic_card["variables"], standard_variables)
    dataset = normalize_soil(dataset, ic_card)
    times = np.datetime64(config["START_TIME"], "ns") + np.array(_IC_HOURS) * np.timedelta64(1, "h")
    selected = dataset[list(names.values())].rename(rename).sel(time=times)
    selected = reassign_long_names_units(selected, long_names, units)
    selected = check_pressure_levels(selected, ic_card, standard_dict["pressure_levels"])
    selected = selected.assign_coords(longitude=selected.longitude % 360).sortby("longitude")
    for card_name, key, climatology in [("static", "STATIC_DATA", False),
                                        ("climatology", "CLIMATOLOGY_DATA", True)]:
        selected, missing = add_fallback(
            selected, missing, read_ic_card(config["HPCROOTDIR"], card_name),
            config[key], climatology, reason=_FALLBACK_REASON,
        )
    # Ocean waves (AIFS ENS 2.0): ERA5 climatology of the calendar day, on EERIE's own land and sea ice.
    selected, missing = add_wave_climatology(selected, missing, config.get("WAVE_CLIMATOLOGY_DATA"),
                                             reason=_WAVE_REASON)
    missing = drop_optional_missing(missing, standard_variables)
    if missing:
        raise ValueError(f"No EERIE/static/climatology source for variable IDs: {sorted(missing)}")
    if "soilLayer" in selected.dims:
        selected = selected.rename({"soilLayer": "SoilLevel"})
    # Land/ocean masks in SST, sea ice and soil variables are expected in EERIE; the wave fields are sea only.
    masked = {"sst", "ci", "swvl1", "swvl2", "sot"} | variables_of_type(standard_variables, "wave")
    for name, da in selected.data_vars.items():
        if name in masked:
            continue
        if not bool(np.isfinite(da).all().compute()):
            raise ValueError(f"Non-finite values in EERIE initial conditions: {name}")
    selected.attrs.update(source="EERIE", eerie_expver=source["expver"],
                          eerie_realization=int(source["realization"]), fallback_source="ERA5 climatology",
                          **source_attributes(source, config["START_TIME"]))
    waves = sorted(set(variables_of_type(standard_variables, "wave")) & set(selected.data_vars))
    if waves:
        selected.attrs["wave_fields"] = ("ERA5 climatology 1991-2020 of the calendar day and UTC hour, masked with "
                                         f"the EERIE land and sea ice: {' '.join(waves)}")
    return selected



def main() -> None:
    args = parse_arguments()
    config = read_config(args.config)
    output = config["INI_DATA_PATH"]
    ic_card = read_ic_card(config["HPCROOTDIR"], config["IC_NAME"])
    standard = read_std_version(config["HPCROOTDIR"], config["STD_VERSION"])
    source = ic_source(ic_card, config)
    print(f"EERIE initial conditions from class={source['class']} expver={source['expver']} "
          f"realization={source['realization']} ({source['description']})", flush=True)
    if os.path.isdir(output) and os.listdir(output):
        with xr.open_zarr(output) as existing:
            variables = standard["variables"]["data"]
            expected = {v["short_name"] for code, v in variables.items() if code not in optional_variables(variables)}
            # ICs written before the realization was recorded are realization 1.
            if (str(existing.attrs.get("eerie_expver")).zfill(4) != source["expver"]
                    or int(existing.attrs.get("eerie_realization", 1)) != source["realization"]
                    or not expected.issubset(existing.data_vars)):
                raise ValueError(f"Existing ICs at {output} do not match the EERIE source (expver "
                                 f"{source['expver']}, realization {source['realization']}) or the standard; "
                                 "use a new INI_DATA_PATH or explicitly remove the old ICs.")
        print(f"Output already exists at {output}, skipping download.")
        return
    grib_paths = download_datasets(
        start_date=config["START_TIME"],
        temp_dir=config.get("ICS_TEMP_DIR") or config["TEMP_DIR"],
        vars_to_take_mars=mars_variables(ic_card, standard["variables"]["data"]),
        grid=".25/.25", expver=source["expver"], realization=source["realization"],
    )
    # The files must be the simulation, member, date and times that were asked for.
    messages = check_grib_source(grib_paths.values(), source, config["START_TIME"], _IC_HOURS)
    print(f"GRIB source check passed: {messages} messages of expver {source['expver']} "
          f"realization {source['realization']}", flush=True)
    dataset = open_and_prepare_datasets(grib_paths)
    checked = lead0_check(dataset, ic_card, config, source)
    selected = prepare_initial_conditions(dataset, config, ic_card, standard, source)
    selected.attrs["aiuq_ics_check"] = checked
    # A failed write must not appear to be a complete set of initial conditions.
    temporary = output + ".partial"
    selected.chunk({"time": 1}).to_zarr(temporary, mode="w", zarr_format=2)
    os.replace(temporary, output)


if __name__ == "__main__":
    main()
