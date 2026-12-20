"""Build the ERA5 ocean-wave climatology used when the IC source has no wave fields (EERIE).

The store (zarr v2, ``WAVE_CLIMATOLOGY_DATA`` in templates/config.yml, by default
``<SUPPORT_FOLDER>/climatology/AIUQ-wave-climatology.zarr``) holds, for each day of the leap-year calendar
(``dayofyear`` 1..366) and UTC hour of the IC states (``hour``, 0 and 6 by default), on the ARCO ERA5 0.25 deg
grid, the 1991-2020 climatology of swh, mwp, cdww (means), mwd (circular mean) and the period bands
h1012 ... h2530 (sqrt of the mean band energy, bands of each year from the wind-sea + 3 swell partitions), plus
the constant model bathymetry wmb. See AIUQst_lib/wave_climatology.py for the definitions and how the ICs use it.

The data are read anonymously from ARCO ERA5 on Google Cloud: 12 fields per (year, day, hour), about 264,000
chunks for 30 years x 366 days x 2 hours. The work is split in day ranges that can run in parallel (Slurm
array, runscripts/build_wave_climatology.sh) and resumes: finished days are recorded next to the store.

    python build_wave_climatology.py init     --output STORE [--hours 0 6] [--first-year 1991] [--last-year 2020]
    python build_wave_climatology.py days     --output STORE --days 1-31 [--workers 32]
    python build_wave_climatology.py finalize --output STORE
"""

# Built-in/Generics
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
import shutil
import sys
import time

# Third party
import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from AIUQst_lib.wave_climatology import (  # noqa: E402
    BANDS, CLIMATOLOGY_VARIABLES, WaveAccumulator, dates_of_calendar_day,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
BULK_NAMES = {
    "swh": "significant_height_of_combined_wind_waves_and_swell",
    "mwp": "mean_wave_period",
    "mwd": "mean_wave_direction",
    "cdww": "coefficient_of_drag_with_waves",
}
# The same partitions as conf/cards/ics/era5_card.yml (auxiliary.wave_partitions).
PARTITIONS = [
    ("significant_height_of_wind_waves", "mean_period_of_wind_waves"),
    ("significant_wave_height_of_first_swell_partition", "mean_wave_period_of_first_swell_partition"),
    ("significant_wave_height_of_second_swell_partition", "mean_wave_period_of_second_swell_partition"),
    ("significant_wave_height_of_third_swell_partition", "mean_wave_period_of_third_swell_partition"),
]
BATHYMETRY = "model_bathymetry"
# Storage as 16-bit unsigned integers: scale (resolution) and the largest value it allows (65534 steps).
PACKING = {"swh": 0.0005, "mwp": 0.0005, "mwd": 0.01, "cdww": 1e-7, **{name: 0.0005 for name in BANDS}}
UNITS = {"swh": "m", "mwp": "s", "mwd": "degree", "cdww": "1", "wmb": "m", **{name: "m" for name in BANDS}}
LONG_NAMES = {
    "swh": "Significant height of combined wind waves and swell, climatological mean",
    "mwp": "Mean wave period, climatological mean",
    "mwd": "Mean wave direction, circular climatological mean",
    "cdww": "Coefficient of drag with waves, climatological mean",
    "wmb": "Model bathymetry",
    **{name: f"Significant wave height of the {lo:g}-{hi:g} s band, sqrt of the climatological mean energy"
       for name, (lo, hi) in zip(BANDS, [(10, 12), (12, 14), (14, 17), (17, 21), (21, 25), (25, 30)])},
}


def open_arco(store: str = ARCO_ERA5) -> xr.Dataset:
    import gcsfs
    return xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(store), chunks=None)


def done_dir(output: str) -> str:
    return os.path.normpath(output) + ".done"


def parse_days(text: str) -> list:
    days = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        days.extend(range(int(first), int(last or first) + 1))
    if not all(1 <= d <= 366 for d in days):
        raise ValueError(f"Days must be within 1..366: {text}")
    return days


# ------------------------------------------------------------------------------- init

def init(output: str, hours, first_year: int, last_year: int, store: str = ARCO_ERA5) -> None:
    """Create the empty store (metadata, coordinates, the constant wmb)."""
    import dask.array as dsa
    from numcodecs import Blosc

    if os.path.exists(output):
        raise FileExistsError(f"{output} exists: remove it or resume with 'days'")
    arco = open_arco(store)
    lat, lon = arco["latitude"].values, arco["longitude"].values
    reference = np.datetime64(f"{last_year}-01-01T00", "ns")
    wmb = arco[BATHYMETRY].sel(time=reference).values.astype("float32")
    shape = (366, len(hours), lat.size, lon.size)
    chunks = (1, len(hours), lat.size, lon.size)
    compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    coords = {"dayofyear": np.arange(1, 367, dtype="int16"), "hour": np.asarray(hours, dtype="int16"),
              "latitude": lat, "longitude": lon}
    ds = xr.Dataset(coords=coords)
    encoding = {}
    for name in CLIMATOLOGY_VARIABLES:
        ds[name] = (("dayofyear", "hour", "latitude", "longitude"),
                    dsa.full(shape, np.nan, chunks=chunks, dtype="float32"))
        ds[name].attrs.update(long_name=LONG_NAMES[name], units=UNITS[name])
        encoding[name] = {"dtype": "uint16", "scale_factor": np.float32(PACKING[name]), "add_offset": np.float32(0),
                          "_FillValue": 65535, "chunks": chunks, "compressor": compressor}
    ds["wmb"] = (("latitude", "longitude"), wmb)
    ds["wmb"].attrs.update(long_name=LONG_NAMES["wmb"], units="m", valid_time=str(reference)[:16])
    encoding["wmb"] = {"dtype": "float32", "compressor": compressor}
    ds["years"] = (("dayofyear", "hour"), np.zeros(shape[:2], dtype="int16"))
    ds["years"].attrs.update(long_name="Number of years averaged")
    encoding["years"] = {"chunks": chunks[:2]}         # one chunk per day: parallel tasks never share one
    ds["dayofyear"].attrs.update(long_name="Day of the leap-year calendar (1 March = 61; 29 February = 60, "
                                           "leap years only)")
    ds["hour"].attrs.update(long_name="UTC hour", units="h")
    ds.attrs.update(
        title="AIUQ ERA5 ocean-wave climatology",
        source=f"ARCO ERA5 ({store})",
        years=f"{first_year}-{last_year}",
        first_year=first_year, last_year=last_year,
        hours=[int(h) for h in hours],
        method=("swh, mwp, cdww: mean over the years where defined; mwd: circular mean (cos/sin); h1012 ... h2530: "
                "sqrt of the mean band energy, bands of each year from the wind-sea and three swell partitions "
                "(AIUQst_lib.waves.wave_period_bands); wmb: ERA5 model bathymetry at the given valid_time"),
        complete="false",
        history=f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ} created by runscripts/build_wave_climatology.py",
    )
    ds.to_zarr(output, mode="w", compute=False, encoding=encoding, zarr_format=2, consolidated=True)
    # The coordinates and wmb are written eagerly by to_zarr; the climatology chunks stay empty (fill value).
    os.makedirs(done_dir(output), exist_ok=True)
    logging.info(f"Created {output}: hours {list(hours)}, years {first_year}-{last_year}")


# ------------------------------------------------------------------------------- days

def read_sample(arco: xr.Dataset, when: np.datetime64, inner: ThreadPoolExecutor) -> dict:
    names = list(BULK_NAMES.values()) + [name for pair in PARTITIONS for name in pair]

    def get(name):
        for attempt in range(6):
            try:
                return name, arco[name].sel(time=when).values
            except Exception as err:            # transient network errors: retry with back-off
                if attempt == 5:
                    raise
                logging.warning(f"{name} {when}: {err}; retrying")
                time.sleep(2 ** attempt)

    return dict(inner.map(get, names))


def build_day(arco, dayofyear: int, hours, years, workers: int) -> tuple:
    """{name: (hour, lat, lon) float32} and the number of years of each hour for one calendar day."""
    jobs = [(h, t) for h in hours for t in dates_of_calendar_day(dayofyear, h, years)]
    accumulators = {h: WaveAccumulator() for h in hours}
    outer = max(1, workers // 4)
    with ThreadPoolExecutor(4 * outer) as inner, ThreadPoolExecutor(outer) as pool:
        futures = [(h, pool.submit(read_sample, arco, t, inner)) for h, t in jobs]
        for h, future in futures:
            sample = future.result()
            accumulators[h].add(swh=sample[BULK_NAMES["swh"]], mwp=sample[BULK_NAMES["mwp"]],
                                mwd=sample[BULK_NAMES["mwd"]], cdww=sample[BULK_NAMES["cdww"]],
                                partitions=[(sample[hn], sample[pn]) for hn, pn in PARTITIONS])
    results = {h: accumulators[h].result() for h in hours}
    fields = {name: np.stack([results[h][name] for h in hours]) for name in CLIMATOLOGY_VARIABLES}
    return fields, [accumulators[h].samples for h in hours]


def write_day(output: str, dayofyear: int, fields: dict, years: list) -> None:
    data = {}
    for name, values in fields.items():
        top = PACKING[name] * 65534
        if np.nanmax(values) >= top:
            logging.warning(f"{name} day {dayofyear}: values above {top} clipped (packing)")
            values = np.where(np.isfinite(values), np.minimum(values, top - PACKING[name]), np.nan)
        data[name] = (("dayofyear", "hour", "latitude", "longitude"), values[None].astype("float32"))
    data["years"] = (("dayofyear", "hour"), np.asarray(years, dtype="int16")[None])
    region = {"dayofyear": slice(dayofyear - 1, dayofyear)}
    xr.Dataset(data).to_zarr(output, region=region, mode="r+", zarr_format=2)


def days(output: str, wanted, workers: int, store: str = ARCO_ERA5) -> None:
    with xr.open_zarr(output, chunks=None) as existing:
        hours = [int(h) for h in existing["hour"].values]
        first, last = int(existing.attrs["first_year"]), int(existing.attrs["last_year"])
    years = list(range(first, last + 1))
    arco = open_arco(store)
    marker = done_dir(output)
    for day in wanted:
        if os.path.exists(os.path.join(marker, str(day))):
            continue
        started = time.time()
        fields, counts = build_day(arco, day, hours, years, workers)
        write_day(output, day, fields, counts)
        with open(os.path.join(marker, str(day)), "w") as f:
            json.dump({"years": counts, "seconds": round(time.time() - started)}, f)
        logging.info(f"day {day}: {counts} years in {time.time() - started:.0f} s")


# ------------------------------------------------------------------------------- finalize

def finalize(output: str) -> None:
    import zarr

    marker = done_dir(output)
    missing = [d for d in range(1, 367) if not os.path.exists(os.path.join(marker, str(d)))]
    if missing:
        raise SystemExit(f"{len(missing)} days not built yet, e.g. {missing[:10]}")
    with xr.open_zarr(output, chunks=None) as ds:
        years = ds["years"].values
        expected = int(ds.attrs["last_year"]) - int(ds.attrs["first_year"]) + 1
    if (years[np.arange(366) != 59] != expected).any():
        raise SystemExit(f"Unexpected numbers of years: {np.unique(years)}")
    group = zarr.open_group(output, mode="r+")
    group.attrs["complete"] = "true"
    group.attrs["history"] = (group.attrs.get("history", "") +
                              f"; {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ} finalized")
    zarr.consolidate_metadata(output)
    shutil.rmtree(marker)
    logging.info(f"{output} complete")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["init", "days", "finalize"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--hours", type=int, nargs="+", default=[0, 6])
    parser.add_argument("--first-year", type=int, default=1991)
    parser.add_argument("--last-year", type=int, default=2020)
    parser.add_argument("--days", default="1-366")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--store", default=ARCO_ERA5)
    args = parser.parse_args(argv)
    if args.step == "init":
        init(args.output, args.hours, args.first_year, args.last_year, args.store)
    elif args.step == "days":
        days(args.output, parse_days(args.days), args.workers, args.store)
    else:
        finalize(args.output)


if __name__ == "__main__":
    main()
