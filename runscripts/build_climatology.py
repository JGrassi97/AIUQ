"""Build the ERA5 climatology that fills the variables an IC source does not have.

The file (netCDF-4, ``CLIMATOLOGY_DATA`` in templates/config.yml, by default
``<SUPPORT_FOLDER>/climatology/AIUQ-climatology.nc``) holds the means of u100, v100 (100 m wind) and clwc, ciwc
(cloud liquid and ice water, 37 pressure levels) by calendar month and UTC hour (00, 06, 12, 18) over 1991-2020, on
the ARCO ERA5 0.25 deg grid. AIUQst_lib.support_data selects the month and the hour of each IC time.

The fields are read anonymously from ARCO ERA5 on Google Cloud: about 44,000 time steps, 2 TB of transfer.

    python build_climatology.py build    --output FILE [--months 1-12] [--workers 16]
                                         [--first-year 1991] [--last-year 2020]
    python build_climatology.py finalize --output FILE [--first-year 1991] [--last-year 2020]

``build`` accumulates one month and hour at a time in ``FILE.parts`` (48 files, 30 GB in total) and saves the sums
every few years: run it again to resume. Different months can run in parallel (runscripts/build_climatology.sh).
Memory: the sums of one month and hour (0.6 GB) plus the fields in transit (up to about 0.4 GB per worker).
``finalize`` writes FILE (up to 15 GB) one month and hour at a time, reads it back, and only then moves it into
place; an existing FILE is kept as ``FILE.before-<date>.bak``.
"""

# Built-in/Generics
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
import shutil
import time

# Third party
import netCDF4
import numpy as np
import xarray as xr

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARIABLES = {
    "u100": ("100m_u_component_of_wind", "m s**-1", "100 metre U wind component"),
    "v100": ("100m_v_component_of_wind", "m s**-1", "100 metre V wind component"),
    "clwc": ("specific_cloud_liquid_water_content", "kg kg**-1", "Specific cloud liquid water content"),
    "ciwc": ("specific_cloud_ice_water_content", "kg kg**-1", "Specific cloud ice water content"),
}
HOURS = (0, 6, 12, 18)
MONTHS = range(1, 13)
CHECKPOINT_YEARS = 5
ATTEMPTS = 6


def open_arco(store: str = ARCO_ERA5) -> xr.Dataset:
    import gcsfs
    return xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(store), chunks=None)


def parse_months(text: str) -> list:
    months = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        months.extend(range(int(first), int(last or first) + 1))
    if not months or not all(1 <= m <= 12 for m in months):
        raise ValueError(f"Months must be within 1..12: {text}")
    return months


def month_times(year: int, month: int, hour: int) -> np.ndarray:
    """The time of ``hour`` UTC on every day of one month."""
    start = np.datetime64(f"{year}-{month:02d}", "M")
    days = np.arange(start.astype("datetime64[D]"), (start + np.timedelta64(1, "M")).astype("datetime64[D]"))
    return days.astype("datetime64[ns]") + np.timedelta64(hour, "h")


def part_path(output: str, month: int, hour: int) -> str:
    return os.path.join(output + ".parts", f"m{month:02d}h{hour:02d}.npz")


# ------------------------------------------------------------------------------- build

def read_field(arco: xr.Dataset, name: str, when: np.datetime64) -> np.ndarray:
    for attempt in range(ATTEMPTS):
        try:
            values = arco[VARIABLES[name][0]].sel(time=when).values
            break
        except Exception as error:              # transient network errors: retry with back-off
            if attempt == ATTEMPTS - 1:
                raise
            logging.warning(f"{name} {when}: {error}; retrying")
            time.sleep(2 ** attempt)
    if not np.isfinite(values).all():           # a chunk missing from the archive reads as NaN
        raise ValueError(f"Non-finite {name} in the archive at {when}")
    return values


def add_month(arco: xr.Dataset, sums: dict, times, pool: ThreadPoolExecutor, workers: int) -> None:
    """Add the fields at ``times`` to ``sums``, with at most ``workers`` fields in memory or in transit."""
    pending = deque()

    def add_oldest():
        name, future = pending.popleft()
        sums[name] += future.result()

    try:
        for when in times:
            for name in VARIABLES:
                if len(pending) >= workers:
                    add_oldest()
                pending.append((name, pool.submit(read_field, arco, name, when)))
        while pending:
            add_oldest()
    finally:
        for _, future in pending:               # after an error: do not wait for the reads not started yet
            future.cancel()


def save_part(path: str, sums: dict, coords: dict, meta: dict) -> None:
    with open(path + ".partial", "wb") as handle:
        np.savez(handle, meta=json.dumps(meta), **coords, **sums)
    os.replace(path + ".partial", path)


def read_meta(part, path: str, expected: dict) -> dict:
    """Metadata of a part; fails when it belongs to another source, period, month or hour."""
    meta = json.loads(str(part["meta"]))
    different = {key: (meta.get(key), value) for key, value in expected.items() if meta.get(key) != value}
    if different:
        raise ValueError(f"{path} was built with other settings (found, expected): {different}. Remove it or use "
                         "another --output.")
    return meta


def part_settings(store: str, first_year: int, last_year: int, month: int, hour: int) -> dict:
    return dict(store=store, first_year=first_year, last_year=last_year, month=month, hour=hour)


def build(output: str, months=MONTHS, first_year: int = 1991, last_year: int = 2020, workers: int = 16,
          store: str = ARCO_ERA5) -> None:
    """Accumulate the sums of each month and hour, resuming from the parts already saved."""
    os.makedirs(output + ".parts", exist_ok=True)
    arco = open_arco(store)
    available = arco["time"].values
    coords = {name: arco[name].values for name in ("level", "latitude", "longitude")}
    shapes = {name: tuple(arco.sizes[d] for d in arco[spec[0]].dims if d != "time")
              for name, spec in VARIABLES.items()}
    with ThreadPoolExecutor(workers) as pool:
        for month in months:
            for hour in HOURS:
                path = part_path(output, month, hour)
                settings = part_settings(store, first_year, last_year, month, hour)
                if os.path.exists(path):
                    with np.load(path) as part:
                        meta = read_meta(part, path, settings)
                        if meta["next_year"] > last_year:
                            continue
                        sums = {name: part[name] for name in VARIABLES}
                else:
                    # float64: the sum of 900 float32 fields keeps their precision
                    meta = {**settings, "next_year": first_year, "samples": 0}
                    sums = {name: np.zeros(shape, dtype="float64") for name, shape in shapes.items()}
                started = time.time()
                for year in range(meta["next_year"], last_year + 1):
                    times = month_times(year, month, hour)
                    if not np.isin(times, available).all():
                        raise ValueError(f"The archive does not have every day of {year}-{month:02d} at {hour:02d} UTC")
                    add_month(arco, sums, times, pool, workers)
                    meta.update(next_year=year + 1, samples=meta["samples"] + len(times))
                    if year == last_year or (year - first_year + 1) % CHECKPOINT_YEARS == 0:
                        save_part(path, sums, coords, meta)
                logging.info(f"month {month} {hour:02d} UTC: {meta['samples']} samples, {time.time() - started:.0f} s")


# ------------------------------------------------------------------------------- finalize

def finalize(output: str, first_year: int = 1991, last_year: int = 2020, store: str = ARCO_ERA5) -> None:
    """Write the means to ``output``, check them, and replace an existing file keeping a backup."""
    index = [(m, h) for m in MONTHS for h in HOURS]
    unfinished = []
    samples = np.zeros((len(MONTHS), len(HOURS)), dtype="int32")
    coords = None
    for month, hour in index:                   # check every part before writing anything
        path = part_path(output, month, hour)
        if not os.path.exists(path):
            unfinished.append(f"month {month} {hour:02d} UTC")
            continue
        with np.load(path) as part:
            meta = read_meta(part, path, part_settings(store, first_year, last_year, month, hour))
            expected = sum(len(month_times(y, month, hour)) for y in range(first_year, last_year + 1))
            if meta["next_year"] <= last_year or meta["samples"] != expected:
                unfinished.append(f"month {month} {hour:02d} UTC")
                continue
            found = {name: part[name] for name in ("level", "latitude", "longitude")}
        coords = coords or found
        if not all(np.array_equal(coords[name], found[name]) for name in coords):
            raise ValueError(f"The grid of {path} differs from that of the other parts")
        samples[month - 1, HOURS.index(hour)] = expected
    if unfinished:
        raise SystemExit(f"{len(unfinished)} of {len(index)} parts not complete, run 'build' again: {unfinished[:8]}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    period = f"{first_year}-01-01/{last_year}-12-31"
    temporary = output + ".partial"
    with netCDF4.Dataset(temporary, "w") as nc:
        nc.setncatts({
            "title": "AIUQ ERA5 climatology by calendar month and UTC hour",
            "source": "ERA5 (Google ARCO)", "source_store": store, "climatology_period": period,
            "history": f"{stamp} created by runscripts/build_climatology.py"})
        axes = {"month": (np.array(MONTHS), "i4", {"long_name": "Calendar month"}),
                "hour": (np.array(HOURS), "i4", {"long_name": "UTC hour"}),
                "level": (coords["level"], "i4", {"long_name": "Pressure level", "units": "hPa"}),
                "latitude": (coords["latitude"], "f8", {"units": "degrees_north"}),
                "longitude": (coords["longitude"], "f8", {"units": "degrees_east"})}
        for name, (values, dtype, attrs) in axes.items():
            nc.createDimension(name, len(values))
            nc.createVariable(name, dtype, (name,))[:] = values
            nc[name].setncatts(attrs)
        nc.createVariable("sample_count", "i4", ("month", "hour"))[:] = samples
        nc["sample_count"].long_name = "Number of ERA5 fields averaged"
        horizontal = ("latitude", "longitude")
        for name, (_, units, long_name) in VARIABLES.items():
            dims = ("month", "hour") + (("level",) if name in ("clwc", "ciwc") else ()) + horizontal
            sizes = tuple(len(coords[d]) for d in horizontal)
            nc.createVariable(name, "f4", dims, zlib=True, complevel=4, shuffle=True,
                              chunksizes=(1,) * (len(dims) - 2) + sizes)
            nc[name].setncatts({
                "units": units, "long_name": long_name, "source": "ERA5 climatology (Google ARCO)",
                "source_store": store, "climatology_period": period,
                "cell_methods": "time: mean within calendar months and UTC hours over years"})
        for month, hour in index:
            with np.load(part_path(output, month, hour)) as part:
                for name in VARIABLES:
                    nc[name][month - 1, HOURS.index(hour)] = mean(part, name, samples[month - 1, HOURS.index(hour)])
            logging.info(f"month {month} {hour:02d} UTC written")
    with netCDF4.Dataset(temporary) as nc:
        nc.set_auto_mask(False)
        for month, hour in index:
            with np.load(part_path(output, month, hour)) as part:
                for name in VARIABLES:
                    expected = mean(part, name, samples[month - 1, HOURS.index(hour)])
                    if not np.array_equal(nc[name][month - 1, HOURS.index(hour)], expected):
                        raise OSError(f"{temporary}: {name} of month {month}, {hour:02d} UTC does not read back")
    if os.path.exists(output):
        backup = f"{output}.before-{stamp}.bak"
        os.link(output, backup)                 # keeps the previous file after os.replace
        logging.info(f"Previous file kept as {backup}")
    os.replace(temporary, output)
    shutil.rmtree(output + ".parts")
    logging.info(f"{output} complete: {period}, {samples.sum()} time steps")


def mean(part, name: str, samples: int) -> np.ndarray:
    return (part[name] / samples).astype("float32")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["build", "finalize"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--months", type=parse_months, default=list(MONTHS), help="build: e.g. 1-3 or 1,7")
    parser.add_argument("--first-year", type=int, default=1991)
    parser.add_argument("--last-year", type=int, default=2020)
    parser.add_argument("--workers", type=int, default=16, help="build: parallel reads")
    args = parser.parse_args(argv)
    if args.first_year > args.last_year:
        parser.error("first-year must be <= last-year")
    if args.workers < 1:
        parser.error("workers must be >= 1")
    output = os.path.realpath(args.output)      # through a link: replace the file, not the link
    if args.step == "build":
        build(output, args.months, args.first_year, args.last_year, args.workers)
    else:
        finalize(output, args.first_year, args.last_year)


if __name__ == "__main__":
    main()
