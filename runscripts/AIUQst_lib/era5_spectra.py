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
    """MARS request (through the CDS) for the ERA5 2D wave spectrum at one analysis time."""
    stamp = np.datetime64(when, "h").astype(object)
    return {"class": "ea", "expver": "1", "stream": "wave", "type": "an", "levtype": "sfc",
            "param": "140251", "direction": f"1/to/{DIRECTIONS}", "frequency": f"1/to/{ERA5_SPECTRUM_FREQUENCIES.size}",
            "date": stamp.strftime("%Y-%m-%d"), "time": stamp.strftime("%H:00:00")}


def retrieve_spectrum(when, target, dataset=DEFAULT_DATASET, timeout=3600, poll=5):
    """Download the ERA5 2D wave spectrum at ``when`` into ``target`` (GRIB) through the CDS API."""
    import requests
    url, key = cds_credentials()
    headers = {"PRIVATE-TOKEN": key}
    response = requests.post(f"{url}/retrieve/v1/processes/{dataset}/execution",
                             json={"inputs": spectrum_request(when)}, headers=headers, timeout=60)
    response.raise_for_status()
    job = response.json()["jobID"]
    start = _time.monotonic()
    while True:
        status = requests.get(f"{url}/retrieve/v1/jobs/{job}", headers=headers, timeout=60)
        status.raise_for_status()
        state = status.json().get("status")
        if state == "successful":
            break
        if state in ("failed", "rejected", "dismissed", "deleted"):
            raise RuntimeError(f"CDS job {job} for the wave spectrum at {when}: {state}")
        if _time.monotonic() - start > timeout:
            raise TimeoutError(f"CDS job {job} for the wave spectrum at {when} still {state} after {timeout} s")
        _time.sleep(poll)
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
    """Direction-integrated spectrum E(f) (m2 s) on the native ERA5 wave grid.

    Returns ``(energy[frequency, point], latitudes, longitudes, sea)``. The GRIB values are
    log10 of the spectral density; missing values inside the sea mean no energy.
    """
    import eccodes
    energy = latitudes = longitudes = sea = None
    with open(path, "rb") as handle:
        while (message := eccodes.codes_grib_new_from_file(handle)) is not None:
            try:
                k = eccodes.codes_get(message, "frequencyNumber") - 1
                values = eccodes.codes_get_values(message)
                missing = eccodes.codes_get(message, "missingValue")
                if energy is None:
                    energy = np.zeros((ERA5_SPECTRUM_FREQUENCIES.size, values.size))
                    sea = np.zeros(values.size, bool)
                    latitudes = eccodes.codes_get_array(message, "latitudes")
                    longitudes = eccodes.codes_get_array(message, "longitudes")
                defined = values != missing
                sea |= defined
                energy[k] += np.where(defined, 10.0 ** np.where(defined, values, 0.0), 0.0) * (2 * np.pi / DIRECTIONS)
            finally:
                eccodes.codes_release(message)
    if energy is None:
        raise ValueError(f"No spectrum in {path}")
    return energy, latitudes, longitudes, sea


def _unit_vectors(latitude, longitude):
    lat, lon = np.deg2rad(latitude), np.deg2rad(longitude)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def spectrum_bands_on_grid(path, latitude, longitude, bands=WAVE_PERIOD_BANDS) -> dict:
    """Period-band heights from one ERA5 spectrum file, on a regular (latitude, longitude) grid.

    Each grid point takes the value of the nearest sea point of the native wave grid; masking
    land is left to the caller. Returns ``{band_name: array[latitude, longitude]}``.
    """
    from scipy.spatial import cKDTree
    energy, lat, lon, sea = read_spectrum(path)
    heights = bands_from_spectrum(energy[:, sea], bands=bands)
    grid_lat, grid_lon = np.meshgrid(np.asarray(latitude), np.asarray(longitude), indexing="ij")
    _, nearest = cKDTree(_unit_vectors(lat[sea], lon[sea])).query(_unit_vectors(grid_lat.ravel(), grid_lon.ravel()))
    return {name: values[nearest].reshape(grid_lat.shape) for name, values in heights.items()}
