"""Build the ERA5 ocean-wave climatology used when the IC source has no wave fields (EERIE).

The store (zarr v2, ``WAVE_CLIMATOLOGY_DATA`` in templates/config.yml, by default
``<SUPPORT_FOLDER>/climatology/AIUQ-wave-climatology.zarr``) holds, for each day of the leap-year calendar
(``dayofyear`` 1..366) and UTC hour of the IC states (``hour``, 0 and 6 by default), on the ARCO ERA5 0.25 deg
grid, the 1991-2020 climatology of swh, mwp, cdww (means), mwd (circular mean) and the period bands
h1012 ... h2530 (sqrt of the mean band energy), plus the constant model bathymetry wmb. The bands are built as
those of the ERA5 ICs: integrated from the ERA5 2D wave spectrum (param 140251, CDS ``reanalysis-era5-complete``,
AIUQst_lib.era5_spectra), on every ``band_day_step``-th calendar day (default 8) of each year; ``finalize``
interpolates the band energy in between (the band climatology is smooth in the season). A store built with
``--band-step 0`` takes the bands from the ARCO wave partitions instead (the old method, not recommended). See
AIUQst_lib/wave_climatology.py for the definitions and how the ICs use it.

``spectra`` asks the CDS for one request per year and month and keeps the band heights in ``STORE.spectra``;
``days`` skips the sample days whose spectra are not there yet.

The bulk fields are read anonymously from ARCO ERA5 on Google Cloud: 4 fields per (year, day, hour), 30 years x
366 days x 2 hours; the spectra (about 125 MB each) come from the CDS: 30 years x 46 sample days = 1,380 with the
default step 8 (one per year and sample day, at 00 UTC, used for every hour). The day ranges can run in parallel (Slurm
array, runscripts/build_wave_climatology.sh) and resumes: finished days are recorded next to the store.

    python build_wave_climatology.py init     --output STORE [--hours 0 6] [--first-year 1991] [--last-year 2020]
                                              [--band-step 8]
    python build_wave_climatology.py spectra  --output STORE [--spectrum-workers 4]
    python build_wave_climatology.py days     --output STORE --days 1-31 [--workers 32]
    python build_wave_climatology.py finalize --output STORE
"""

# Built-in/Generics
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from AIUQst_lib.era5_spectra import heights_on_grid, read_spectra, retrieve_spectrum  # noqa: E402
from AIUQst_lib.wave_climatology import (  # noqa: E402
    BANDS, CLIMATOLOGY_VARIABLES, WaveAccumulator, dates_of_calendar_day,
)
from AIUQst_lib.waves import bands_from_spectrum  # noqa: E402

BAND_DAY_STEP = 8               # default: spectra on days 1, 9, 17 ... of the leap-year calendar
SPECTRUM_TIMEOUT = 6 * 3600     # s in the CDS queue before a request is cancelled and sent again
SPECTRUM_ATTEMPTS = 12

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

def init(output: str, hours, first_year: int, last_year: int, store: str = ARCO_ERA5,
         band_step: int = BAND_DAY_STEP) -> None:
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
        band_day_step=int(band_step),
        method=("swh, mwp, cdww: mean over the years where defined; mwd: circular mean (cos/sin); h1012 ... h2530: "
                + ("sqrt of the mean band energy of each year's bands integrated from the ERA5 2D wave spectrum "
                   f"(AIUQst_lib.waves.bands_from_spectrum) on every {band_step}-th calendar day, interpolated in "
                   "between" if band_step else "sqrt of the mean band energy, bands of each year from the wind-sea "
                   "and three swell partitions (AIUQst_lib.waves.wave_period_bands)")
                + "; wmb: ERA5 model bathymetry at the given valid_time"),
        complete="false",
        history=f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ} created by runscripts/build_wave_climatology.py",
    )
    ds.to_zarr(output, mode="w", compute=False, encoding=encoding, zarr_format=2, consolidated=True)
    # The coordinates and wmb are written eagerly by to_zarr; the climatology chunks stay empty (fill value).
    os.makedirs(done_dir(output), exist_ok=True)
    logging.info(f"Created {output}: hours {list(hours)}, years {first_year}-{last_year}")


# ------------------------------------------------------------------------------- days

def read_sample(arco: xr.Dataset, when: np.datetime64, inner: ThreadPoolExecutor, partitions: bool = True) -> dict:
    names = list(BULK_NAMES.values()) + ([name for pair in PARTITIONS for name in pair] if partitions else [])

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


def spectrum_cache(tmpdir: str, when: np.datetime64) -> str:
    return os.path.join(tmpdir, f"bands_{np.datetime_as_string(when, unit='h')}.npz")


def band_times(dayofyear: int, hours, years) -> list:
    """Spectrum times of one calendar day: one per year, at the first hour (the band climatology hardly changes
    in 6 h, so every hour of the day takes the same bands)."""
    return [np.datetime64(t, "h") for t in dates_of_calendar_day(dayofyear, int(hours[0]), years)]


def fetch_month(times: list, tmpdir: str) -> None:
    """One CDS request for the spectra of ``times`` (same month and hour); the band heights of each, on the sea
    points of the native wave grid, are written to the cache."""
    times = [t for t in times if not os.path.exists(spectrum_cache(tmpdir, t))]
    if not times:
        return
    target = os.path.join(tmpdir, f"spectra_{np.datetime_as_string(times[0], unit='h')}.grib")
    try:
        for attempt in range(SPECTRUM_ATTEMPTS):
            try:
                retrieve_spectrum(times, target, timeout=SPECTRUM_TIMEOUT, poll=20)
                break
            except Exception as err:                # queue or network problems: retry with back-off
                if attempt == SPECTRUM_ATTEMPTS - 1:
                    raise
                logging.warning(f"spectra {[str(t) for t in times]}: {err}; retrying")
                time.sleep(min(60 * 2 ** attempt, 900))
        spectra = read_spectra(target)
        if set(spectra) != set(times):
            raise ValueError(f"Asked for {times}, got {sorted(spectra)}")
        for when, (energy, latitude, longitude, sea) in spectra.items():
            path = spectrum_cache(tmpdir, when)
            with open(path + ".part", "wb") as handle:
                np.savez(handle, latitude=latitude[sea], longitude=longitude[sea],
                         **{name: values.astype("float32")
                            for name, values in bands_from_spectrum(energy[:, sea]).items()})
            os.replace(path + ".part", path)
    finally:
        for path in (target, target + ".part"):
            if os.path.exists(path):
                os.remove(path)


def fetch_spectra(output: str, wanted, spectrum_workers: int) -> None:
    """Fill the cache with the spectra that the days not built yet still need, one request per year and month."""
    with xr.open_zarr(output, chunks=None) as existing:
        hours = [int(h) for h in existing["hour"].values]
        years = list(range(int(existing.attrs["first_year"]), int(existing.attrs["last_year"]) + 1))
        step = int(existing.attrs.get("band_day_step", 0))
    if not step:
        return
    tmpdir = os.path.normpath(output) + ".spectra"
    os.makedirs(tmpdir, exist_ok=True)
    months = {}
    for day in wanted:
        if (day - 1) % step or os.path.exists(os.path.join(done_dir(output), str(day))):
            continue
        for when in band_times(day, hours, years):
            if not os.path.exists(spectrum_cache(tmpdir, when)):
                months.setdefault(str(when)[:7], []).append(when)
    logging.info(f"{sum(map(len, months.values()))} spectra to fetch in {len(months)} monthly requests")
    failed = []
    with ThreadPoolExecutor(spectrum_workers) as pool:
        futures = {pool.submit(fetch_month, times, tmpdir): month for month, times in sorted(months.items())}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
                logging.info(f"request {n}/{len(months)} done: {futures[future]}")
            except Exception as err:
                failed.append(futures[future])
                logging.error(f"request for {futures[future]} failed: {err}")
    if failed:
        raise SystemExit(f"{len(failed)} monthly requests failed, run 'spectra' again: {sorted(failed)}")


def cached_bands(when: np.datetime64, latitude, longitude, tmpdir: str) -> dict:
    """{band: height[latitude, longitude]} integrated from the ERA5 2D spectrum at ``when`` (as the ERA5 ICs)."""
    with np.load(spectrum_cache(tmpdir, when)) as cache:
        heights = {name: cache[name] for name in cache.files if name not in ("latitude", "longitude")}
        return heights_on_grid(heights, cache["latitude"], cache["longitude"], latitude, longitude)


def build_day(arco, dayofyear: int, hours, years, workers: int, band_step: int = 0,
              tmpdir: str = ".") -> tuple:
    """{name: (hour, lat, lon) float32} and the number of years of each hour for one calendar day.

    With ``band_step`` > 0 the bands come from the 2D spectrum on the days 1, 1 + step, ... (and are left out of
    the other days: ``interpolate_band_days`` fills them); with 0, from the ARCO wave partitions."""
    spectrum_day = band_step > 0 and (dayofyear - 1) % band_step == 0
    jobs = [(h, t) for h in hours for t in dates_of_calendar_day(dayofyear, h, years)]
    accumulators = {h: WaveAccumulator() for h in hours}
    outer = max(1, workers // 4)
    bands = {}
    if spectrum_day:                            # one spectrum per (year, day), reused for every hour
        for t in band_times(dayofyear, hours, years):
            bands[t.astype("datetime64[D]")] = cached_bands(t, arco["latitude"].values, arco["longitude"].values,
                                                            tmpdir)
    with ThreadPoolExecutor(4 * outer) as inner, ThreadPoolExecutor(outer) as pool:
        futures = [(h, t, pool.submit(read_sample, arco, t, inner, band_step == 0),
                    bands.get(t.astype("datetime64[D]"))) for h, t in jobs]
        for h, t, future, spectrum in futures:
            sample = future.result()
            kwargs = {}
            if spectrum is not None:                # waves exist only where the sample's own swh is defined
                sea = np.isfinite(sample[BULK_NAMES["swh"]])
                kwargs["bands"] = {name: np.where(sea, values, np.nan) for name, values in spectrum.items()}
            elif band_step == 0:
                kwargs["partitions"] = [(sample[hn], sample[pn]) for hn, pn in PARTITIONS]
            accumulators[h].add(swh=sample[BULK_NAMES["swh"]], mwp=sample[BULK_NAMES["mwp"]],
                                mwd=sample[BULK_NAMES["mwd"]], cdww=sample[BULK_NAMES["cdww"]], **kwargs)
    results = {h: accumulators[h].result() for h in hours}
    fields = {name: np.stack([results[h][name] for h in hours]) for name in results[hours[0]]}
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
        band_step = int(existing.attrs.get("band_day_step", 0))
    tmpdir = os.path.normpath(output) + ".spectra"
    years = list(range(first, last + 1))
    arco = open_arco(store)
    marker = done_dir(output)
    for day in wanted:
        if os.path.exists(os.path.join(marker, str(day))):
            continue
        if band_step and (day - 1) % band_step == 0:
            missing = [t for t in band_times(day, hours, years) if not os.path.exists(spectrum_cache(tmpdir, t))]
            if missing:
                logging.info(f"day {day}: {len(missing)} spectra not fetched yet, skipped")
                continue
        started = time.time()
        fields, counts = build_day(arco, day, hours, years, workers, band_step, tmpdir)
        write_day(output, day, fields, counts)
        with open(os.path.join(marker, str(day)), "w") as f:
            json.dump({"years": counts, "seconds": round(time.time() - started)}, f)
        logging.info(f"day {day}: {counts} years in {time.time() - started:.0f} s")


# ------------------------------------------------------------------------------- finalize

def interpolate_band_days(output: str, step: int) -> None:
    """Fill the band climatology of the days without spectra: linear in the calendar day (period 366) between
    the neighbouring sample days, on the band energy H**2."""
    samples = np.arange(1, 367, step)
    for name in BANDS:                          # one band at a time: all of them do not fit in a small job
        with xr.open_zarr(output, chunks=None) as ds:
            energy = ds[name].isel(dayofyear=samples - 1).values.astype("float32") ** 2
        top = PACKING[name] * 65534
        for day in range(1, 367):
            if (day - 1) % step == 0:
                continue
            i = int(np.searchsorted(samples, day)) - 1
            lo, hi = int(samples[i]), int(samples[i + 1]) if i + 1 < samples.size else int(samples[0]) + 366
            weight = np.float32((day - lo) / (hi - lo))
            e_lo, e_hi = energy[i], energy[(i + 1) % samples.size]
            both = np.isfinite(e_lo) & np.isfinite(e_hi)
            mixed = np.where(both, (1 - weight) * e_lo + weight * e_hi, np.where(np.isfinite(e_lo), e_lo, e_hi))
            values = np.sqrt(mixed)
            values = np.where(np.isfinite(values), np.minimum(values, top - PACKING[name]), np.nan)
            data = {name: (("dayofyear", "hour", "latitude", "longitude"), values[None].astype("float32"))}
            xr.Dataset(data).to_zarr(output, region={"dayofyear": slice(day - 1, day)}, mode="r+", zarr_format=2)
        logging.info(f"{name} interpolated")
    logging.info(f"band energy interpolated between the sample days (step {step})")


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
    step = int(zarr.open_group(output, mode="r").attrs.get("band_day_step", 0))
    if step > 0:
        interpolate_band_days(output, step)
    group = zarr.open_group(output, mode="r+")
    group.attrs["complete"] = "true"
    group.attrs["history"] = (group.attrs.get("history", "") +
                              f"; {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ} finalized")
    zarr.consolidate_metadata(output)
    shutil.rmtree(marker)
    shutil.rmtree(os.path.normpath(output) + ".spectra", ignore_errors=True)
    logging.info(f"{output} complete")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["init", "spectra", "days", "finalize"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--hours", type=int, nargs="+", default=[0, 6])
    parser.add_argument("--first-year", type=int, default=1991)
    parser.add_argument("--last-year", type=int, default=2020)
    parser.add_argument("--days", default="1-366")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--band-step", type=int, default=BAND_DAY_STEP,
                        help="init: spectra every N-th calendar day (0: bands from the ARCO partitions)")
    parser.add_argument("--spectrum-workers", type=int, default=4, help="spectra: parallel CDS requests")
    parser.add_argument("--store", default=ARCO_ERA5)
    args = parser.parse_args(argv)
    if args.step == "init":
        init(args.output, args.hours, args.first_year, args.last_year, args.store, args.band_step)
    elif args.step == "spectra":
        fetch_spectra(args.output, parse_days(args.days), args.spectrum_workers)
    elif args.step == "days":
        days(args.output, parse_days(args.days), args.workers, args.store)
    else:
        finalize(args.output)


if __name__ == "__main__":
    main()
