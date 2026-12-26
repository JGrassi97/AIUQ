"""
ERA5 2D ocean-wave spectra (param 140251, 24 directions x 30 frequencies) from the Copernicus
Climate Data Store, used to build the significant wave heights per period band (h1012 ... h2530)
that ERA5 does not archive.

The spectra are not on the CDS disks: they come from the ERA5 MARS archive through the CDS dataset
``reanalysis-era5-complete`` (about 125 MB and well under a minute per time step when the queue is
short). Access needs a CDS account: the key is read from CDSAPI_URL/CDSAPI_KEY or ~/.cdsapirc.
The CDS API is called with plain ``requests`` so that no extra package is needed in the images.
"""

# Built-in/Generics
import logging
import os
import time as _time

# Third party
import numpy as np

# Local
from AIUQst_lib.waves import ERA5_SPECTRUM_FREQUENCIES, WAVE_PERIOD_BANDS, bands_from_spectrum

DEFAULT_DATASET = "reanalysis-era5-complete"
DIRECTIONS = 24
# Longest wait for one CDS request (s). The request goes to the MARS tapes and its time is almost all queue:
# under a minute to a quarter of an hour on a quiet day, more than an hour on a busy one. One hour was too
# short (5 of 16 start dates of two reforecasts gave up with the request still queued).
DEFAULT_TIMEOUT = 6 * 3600
MAX_POLL = 60     # s between two status requests, once the wait is long


def cds_credentials() -> tuple:
    """(url, key) from the environment or ~/.cdsapirc; raises if there is no key."""
    url, key = os.environ.get("CDSAPI_URL"), os.environ.get("CDSAPI_KEY")
    rc = os.environ.get("CDSAPI_RC", os.path.expanduser("~/.cdsapirc"))
    if (not url or not key) and os.path.exists(rc):
        with open(rc) as handle:
            for line in handle:
                name, _, value = line.partition(":")
                if name.strip() == "url" and not url:
                    url = value.strip()
                elif name.strip() == "key" and not key:
                    key = value.strip()
    if not key:
        raise RuntimeError("No CDS key: set CDSAPI_URL/CDSAPI_KEY or write ~/.cdsapirc")
    return (url or "https://cds.climate.copernicus.eu/api").rstrip("/"), key


def spectrum_request(when) -> dict:
    """MARS request (through the CDS) for the ERA5 2D wave spectrum at one analysis time, or at several dates
    of the same hour (cheaper on the CDS: one queued job, one tape; keep them within one month)."""
    stamps = [stamp.astype(object) for stamp in np.atleast_1d(np.asarray(when, dtype="datetime64[h]"))]
    if len({stamp.hour for stamp in stamps}) != 1:
        raise ValueError(f"One request takes a single hour: {when}")
    return {"class": "ea", "expver": "1", "stream": "wave", "type": "an", "levtype": "sfc",
            "param": "140251", "direction": f"1/to/{DIRECTIONS}", "frequency": f"1/to/{ERA5_SPECTRUM_FREQUENCIES.size}",
            "date": "/".join(stamp.strftime("%Y-%m-%d") for stamp in stamps), "time": stamps[0].strftime("%H:00:00")}


def retrieve_spectrum(when, target, dataset=DEFAULT_DATASET, timeout=DEFAULT_TIMEOUT, poll=5):
    """Download the ERA5 2D wave spectrum at ``when`` (one time or several, see ``spectrum_request``) into
    ``target`` (GRIB) through the CDS API, waiting up to ``timeout`` seconds for the CDS job. The status is
    asked every ``poll`` seconds at first, then less and less often (up to every ``MAX_POLL`` seconds). A job
    given up on (timeout, error, interrupt) is cancelled: left behind, it stays in the account's queue and
    delays or gets rejected the following ones."""
    import requests
    url, key = cds_credentials()
    headers = {"PRIVATE-TOKEN": key}
    response = requests.post(f"{url}/retrieve/v1/processes/{dataset}/execution",
                             json={"inputs": spectrum_request(when)}, headers=headers, timeout=60)
    response.raise_for_status()
    job = response.json()["jobID"]
    start = _time.monotonic()
    delay, last_state = poll, None
    try:
        while True:
            status = requests.get(f"{url}/retrieve/v1/jobs/{job}", headers=headers, timeout=60)
            status.raise_for_status()
            state = status.json().get("status")
            if state != last_state:
                logging.info(f"CDS job {job} for the wave spectrum at {when}: {state} "
                             f"after {_time.monotonic() - start:.0f} s")
                last_state = state
            if state == "successful":
                break
            if state in ("failed", "rejected", "dismissed", "deleted"):
                raise RuntimeError(f"CDS job {job} for the wave spectrum at {when}: {state}")
            if _time.monotonic() - start > timeout:
                raise TimeoutError(f"CDS job {job} for the wave spectrum at {when} still {state} after {timeout} s")
            _time.sleep(delay)
            delay = min(delay * 1.5, max(poll, MAX_POLL))
    except BaseException:
        try:
            requests.delete(f"{url}/retrieve/v1/jobs/{job}", headers=headers, timeout=60).raise_for_status()
        except Exception as err:
            logging.warning(f"CDS job {job} could not be cancelled: {err}")
        raise
    results = requests.get(f"{url}/retrieve/v1/jobs/{job}/results", headers=headers, timeout=60)
    results.raise_for_status()
    href = results.json()["asset"]["value"]["href"]
    with requests.get(href, stream=True, timeout=600) as download:
        download.raise_for_status()
        with open(target + ".part", "wb") as handle:
            for chunk in download.iter_content(chunk_size=1 << 22):
                handle.write(chunk)
    os.replace(target + ".part", target)
    logging.info(f"ERA5 wave spectrum at {when}: {os.path.getsize(target) / 1e6:.0f} MB")
    return target


def read_spectrum(path) -> tuple:
    """``read_spectra`` for a file holding a single time."""
    spectra = read_spectra(path)
    if len(spectra) != 1:
        raise ValueError(f"{len(spectra)} times in {path}: use read_spectra")
    return next(iter(spectra.values()))


def read_spectra(path) -> dict:
    """Direction-integrated spectra E(f) (m2 s) on the native ERA5 wave grid, ``{time: spectrum}``.

    Each spectrum is ``(energy[frequency, point], latitudes, longitudes, sea)``. The GRIB values are
    log10 of the spectral density; missing values inside the sea mean no energy.
    """
    import eccodes
    spectra, latitudes, longitudes = {}, None, None
    with open(path, "rb") as handle:
        while (message := eccodes.codes_grib_new_from_file(handle)) is not None:
            try:
                date = str(eccodes.codes_get(message, "dataDate"))
                hour = eccodes.codes_get(message, "dataTime") // 100
                when = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}T{hour:02d}", "h")
                k = eccodes.codes_get(message, "frequencyNumber") - 1
                values = eccodes.codes_get_values(message)
                missing = eccodes.codes_get(message, "missingValue")
                if latitudes is None:
                    latitudes = eccodes.codes_get_array(message, "latitudes")
                    longitudes = eccodes.codes_get_array(message, "longitudes")
                if when not in spectra:
                    spectra[when] = (np.zeros((ERA5_SPECTRUM_FREQUENCIES.size, values.size)),
                                     np.zeros(values.size, bool))
                energy, sea = spectra[when]
                defined = values != missing
                sea |= defined
                energy[k] += np.where(defined, 10.0 ** np.where(defined, values, 0.0), 0.0) * (2 * np.pi / DIRECTIONS)
            finally:
                eccodes.codes_release(message)
    if not spectra:
        raise ValueError(f"No spectrum in {path}")
    return {when: (energy, latitudes, longitudes, sea) for when, (energy, sea) in spectra.items()}


def _unit_vectors(latitude, longitude):
    lat, lon = np.deg2rad(latitude), np.deg2rad(longitude)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def heights_on_grid(heights, points_latitude, points_longitude, latitude, longitude) -> dict:
    """``{name: array[latitude, longitude]}``: each grid point takes the value of the nearest sea point."""
    from scipy.spatial import cKDTree
    grid_lat, grid_lon = np.meshgrid(np.asarray(latitude), np.asarray(longitude), indexing="ij")
    _, nearest = cKDTree(_unit_vectors(points_latitude, points_longitude)).query(
        _unit_vectors(grid_lat.ravel(), grid_lon.ravel()))
    return {name: values[nearest].reshape(grid_lat.shape) for name, values in heights.items()}


def spectrum_bands_on_grid(path, latitude, longitude, bands=WAVE_PERIOD_BANDS) -> dict:
    """Period-band heights from a file with one ERA5 spectrum, on a regular (latitude, longitude) grid.

    Each grid point takes the value of the nearest sea point of the native wave grid; masking
    land is left to the caller. Returns ``{band_name: array[latitude, longitude]}``.
    """
    energy, lat, lon, sea = read_spectrum(path)
    return heights_on_grid(bands_from_spectrum(energy[:, sea], bands=bands), lat[sea], lon[sea], latitude, longitude)
