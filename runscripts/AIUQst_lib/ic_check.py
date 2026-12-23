"""
Checks that the initial conditions are the state they claim to be.

A climate simulation archived as an ensemble has many states for the same date: one per experiment and member.
Reading the wrong one gives perfectly valid fields, and a forecast that is as far from the intended member at
lead 0 as from any other. Two checks catch it before a GPU is used (PREPARE_ICS):

  verify_messages / check_grib_source
      every GRIB message carries the class, expver, realization, date and time that were asked for;
  check_against_store
      the state is close to the same member in a store of daily means of the same simulation, and closer to
      it than to every other member (lead-0 check).

Store layout (the EERIE store of the AIUQ climatologies, one file per variable, member and month):
    <root>/<var>/r<NN>/<anything>-<var>-r<NN>-<YYYY>-<MM>.nc
    <var>(valid_time, level, latitude, longitude), daily means, valid_time = the day at 00 UTC;
    global attribute "source" naming the simulation ("... expver=0002 ...").
"""

# Built-in/Generics
import glob
import os
import re
from typing import Dict, Iterable, List, Optional

# Third party
import numpy as np
import xarray as xr

# Local
from AIUQst_lib.support_data import align_support_grid

GRIB_KEYS = ("class", "experimentVersionNumber", "realization", "dataDate", "dataTime")


class ICCheckError(ValueError):
    """The initial conditions are not the state that was asked for."""


# ------------------------------------------------------------------------------------------ GRIB headers
def read_grib_keys(paths: Iterable[str]) -> List[dict]:
    """The identification keys of every message of the GRIB files (needs ecCodes)."""
    import eccodes

    messages = []
    for path in paths:
        with open(path, "rb") as handle:
            while True:
                gid = eccodes.codes_grib_new_from_file(handle)
                if gid is None:
                    break
                try:
                    keys = {"file": os.path.basename(path)}
                    for key in GRIB_KEYS + ("shortName",):
                        try:
                            keys[key] = eccodes.codes_get(gid, key)
                        except Exception:                   # key absent from this message
                            keys[key] = None
                    messages.append(keys)
                finally:
                    eccodes.codes_release(gid)
    return messages


def verify_messages(messages: Iterable[dict], source: dict, date: str, hours: Iterable[int]) -> int:
    """Raise ICCheckError unless every message is of ``source`` (class, expver, realization), ``date`` and ``hours``.

    Returns the number of messages checked.
    """
    expected_date = int(str(date)[:10].replace("-", ""))
    expected_times = {int(h) * 100 for h in hours}
    wrong, count, seen_times = [], 0, set()
    for message in messages:
        count += 1
        found = (str(message.get("class")), str(message.get("experimentVersionNumber")).zfill(4),
                 str(message.get("realization")), message.get("dataDate"))
        wanted = (str(source["class"]), str(source["expver"]).zfill(4), str(int(source["realization"])),
                  expected_date)
        time = message.get("dataTime")
        seen_times.add(time)
        if found != wanted or time not in expected_times:
            wrong.append(f"{message.get('file', '?')}:{message.get('shortName', '?')} class={found[0]} "
                         f"expver={found[1]} realization={found[2]} date={found[3]} time={time}")
    if count == 0:
        raise ICCheckError("No GRIB message to check: the retrieval returned nothing.")
    if wrong:
        raise ICCheckError(
            f"{len(wrong)} of {count} GRIB messages are not class={source['class']} expver={source['expver']} "
            f"realization={source['realization']} date={expected_date} time in {sorted(expected_times)}: "
            + "; ".join(wrong[:5]) + (" ..." if len(wrong) > 5 else ""))
    if seen_times != expected_times:
        raise ICCheckError(f"GRIB messages cover times {sorted(seen_times)}, expected {sorted(expected_times)}.")
    return count


def check_grib_source(paths: Iterable[str], source: dict, date: str, hours: Iterable[int]) -> int:
    """``verify_messages`` on the messages of the downloaded GRIB files."""
    return verify_messages(read_grib_keys(paths), source, date, hours)


# ------------------------------------------------------------------------------------------ lead-0 check
def store_members(store: str, variable: str) -> List[int]:
    """Members (r<NN> folders) of ``variable`` in the store."""
    folders = glob.glob(os.path.join(store, variable, "r[0-9]*"))
    return sorted(int(os.path.basename(f)[1:]) for f in folders if os.path.basename(f)[1:].isdigit())


def _store_file(store: str, variable: str, member: int, day: np.datetime64) -> Optional[str]:
    month = str(day)[:7]
    found = sorted(glob.glob(os.path.join(store, variable, f"r{member:02d}", f"*-{variable}-r{member:02d}-{month}.nc")))
    return found[0] if found else None


def _store_field(path: str, variable: str, level: float, day: np.datetime64) -> Optional[xr.DataArray]:
    """Daily mean of ``day`` on ``level``; None when the day is not in the file."""
    with xr.open_dataset(path) as ds:
        field = ds[variable]
        if day not in field.valid_time.values.astype("datetime64[D]"):
            return None
        return field.sel(valid_time=day, level=level).load()


def store_expver(path: str) -> Optional[str]:
    """expver named in the global attribute "source" of a store file, if any."""
    with xr.open_dataset(path) as ds:
        match = re.search(r"expver\s*=\s*(\w+)", str(ds.attrs.get("source", "")))
    return match.group(1).zfill(4) if match else None


def weighted_mae(a: xr.DataArray, b: xr.DataArray) -> float:
    """Area-weighted mean absolute difference of two fields on the same regular grid."""
    b = b.sel(latitude=a.latitude, longitude=a.longitude)
    weights = np.cos(np.deg2rad(a.latitude))
    return float(np.abs(a - b).weighted(weights).mean(("latitude", "longitude")))


def check_against_store(field: xr.DataArray, store: Optional[str], source: dict, date: str,
                        variable: str = "t", level: float = 850, max_mae: float = 2.0) -> str:
    """Lead-0 check of an initial field against a store of daily means of the same simulation.

    ``field`` is the initial field of ``variable`` on ``level`` (latitude, longitude), usually the mean of the
    IC times. It is compared with the daily mean of ``date`` of every member of the store. Returns the text
    to record in the metadata; raises ICCheckError when the source member is further than ``max_mae`` or
    another member is closer. When the comparison cannot be made (no store, another simulation, month not in
    the store) the text starts with "not run" and says why: nothing is raised.
    """
    member = int(source["realization"])
    day = np.datetime64(str(date)[:10], "D")
    if not store:
        return "not run: no store configured (IC_CHECK.STORE)"
    if not os.path.isdir(store):
        return f"not run: store {store} not found"
    path = _store_file(store, variable, member, day)
    if path is None:
        return f"not run: {str(day)[:7]} of member r{member:02d} is not in {store}"
    expver = store_expver(path)
    if expver and expver != str(source["expver"]).zfill(4):
        return (f"not run: the store holds expver {expver}, the initial conditions are expver "
                f"{source['expver']} (a different simulation)")

    mae: Dict[int, float] = {}
    target = None
    for other in store_members(store, variable):
        other_path = _store_file(store, variable, other, day)
        daily = _store_field(other_path, variable, level, day) if other_path else None
        if daily is None:
            continue
        if target is None:                                   # the initial field on the grid of the store
            target = align_support_grid(field.to_dataset(name="x"), daily)["x"].load()
        mae[other] = weighted_mae(target, daily)
    if member not in mae:
        return f"not run: {day} of member r{member:02d} is not in {store}"

    own = mae[member]
    others = {m: v for m, v in mae.items() if m != member}
    table = ", ".join(f"r{m:02d} {v:.2f}" for m, v in sorted(mae.items()))
    what = f"{variable}{int(level)} MAE against the daily means of {day} in {store}"
    if own > max_mae:
        raise ICCheckError(f"Lead-0 check failed: {what} is {own:.2f} for the source member r{member:02d}, "
                           f"above the limit {max_mae:.2f} ({table}). The initial conditions are not the state "
                           f"of expver {source['expver']} realization {member} on that day.")
    if others and min(others.values()) <= own:
        closest = min(others, key=others.get)
        raise ICCheckError(f"Lead-0 check failed: {what} is lower for r{closest:02d} ({others[closest]:.2f}) than "
                           f"for the source member r{member:02d} ({own:.2f}) ({table}).")
    rest = f"; other members {min(others.values()):.2f}-{max(others.values()):.2f}" if others else ""
    return f"passed: {variable}{int(level)} MAE {own:.2f} against r{member:02d} of {store} on {day}{rest} (limit {max_mae:.2f})"
