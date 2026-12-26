"""
Initial conditions from ARCO ERA5 (Google Cloud, 0.25 deg, 37 pressure levels), written in the
AIUQ-st convention. Variables the archive does not have come from the static support file, the
ERA5 climatology, or are derived (the wave heights per period band, from the ERA5 2D wave spectrum
or, without it, from the wave partitions).
"""

# Built-in/Generics
import logging
import os
import shutil
import tempfile

# Third party
import gcsfs
import numpy as np
import xarray as xr

# Local
from AIUQst_lib.functions import parse_arguments, read_config
from AIUQst_lib.pressure_levels import check_pressure_levels
from AIUQst_lib.cards import read_ic_card, read_model_card, read_std_version
from AIUQst_lib.variables import reassign_long_names_units, define_ics_mappers, drop_optional_missing
from AIUQst_lib.waves import wave_period_bands
from AIUQst_lib.era5_spectra import DEFAULT_TIMEOUT, retrieve_spectrum, spectrum_bands_on_grid
from AIUQst_lib.support_data import align_support_grid

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def spectrum_bands(selected: xr.Dataset, spectrum: dict, workdir: str | None) -> dict:
    """Period-band heights at the times of ``selected`` from the ERA5 2D wave spectra (CDS).

    Returns ``{band_name: DataArray(time, latitude, longitude)}``; raises if a spectrum cannot be
    fetched or read. The spectra are downloaded to a temporary folder and deleted afterwards.
    """
    dataset = spectrum.get("dataset", "reanalysis-era5-complete")
    timeout = int(spectrum.get("timeout_s", DEFAULT_TIMEOUT))
    latitude, longitude = selected["latitude"].values, selected["longitude"].values
    per_time = []
    with tempfile.TemporaryDirectory(prefix="era5_wave_spectra_", dir=workdir) as tmp:
        for when in selected["time"].values:
            path = retrieve_spectrum(when, os.path.join(tmp, "spectrum.grib"), dataset=dataset, timeout=timeout)
            per_time.append(spectrum_bands_on_grid(path, latitude, longitude))
            os.remove(path)
    coords = {"time": selected["time"].values, "latitude": latitude, "longitude": longitude}
    return {name: xr.DataArray(np.stack([bands[name] for bands in per_time]), dims=("time", "latitude", "longitude"),
                               coords=coords) for name in per_time[0]}


def model_uses_wave_bands(hpcrootdir: str, model: str, ic_card: dict) -> bool:
    """True if the model's card lists one of the period bands (or if the card cannot be read).

    Only then are the ERA5 2D wave spectra worth fetching (two CDS requests of about 125 MB per start
    date, which can queue for more than an hour); the other models never read the bands.
    """
    bands = {code for code, spec in ic_card["variables"].items() if spec.get("derived") == "wave_period_bands"}
    try:
        return bool(bands & set(read_model_card(hpcrootdir, model)["variables"]))
    except (OSError, KeyError, TypeError):
        return True


def derive_wave_bands(archive: xr.Dataset, selected: xr.Dataset, ic_card: dict,
                      missing: dict | None, workdir: str | None = None, use_spectrum: bool = True) -> tuple:
    """Significant wave heights per period band ('derived: wave_period_bands' in the card).

    ERA5 does not archive h1012 ... h2530. With ``auxiliary.wave_spectrum`` in the card they are
    integrated from the ERA5 2D wave spectrum (CDS, needs a CDS key); if that is not configured,
    fails or ``use_spectrum`` is False (a model that does not read the bands), they are approximated
    from the wave partitions listed under ``auxiliary.wave_partitions``
    with the spectral shape ``auxiliary.wave_partition_shape`` (default 'jonswap'; see
    AIUQst_lib.waves). The partitions also give the sea mask. Returns the dataset with the derived
    fields and the still-missing variables.
    """
    wanted = {code: spec for code, spec in ic_card["variables"].items()
              if spec.get("derived") == "wave_period_bands" and missing and code in missing}
    auxiliary = ic_card.get("auxiliary") or {}
    partitions = auxiliary.get("wave_partitions") or []
    if not wanted or not partitions:
        return selected, missing
    names = [n for pair in partitions for n in pair]
    absent = [n for n in names if n not in archive]
    if absent:
        logging.warning(f"Wave partitions {absent} not in the archive: period bands not derived")
        return selected, missing
    source = archive[names].sel(time=selected["time"].values).compute()
    source["longitude"] = source["longitude"] % 360
    source = source.sortby("longitude")
    shape = auxiliary.get("wave_partition_shape", "jonswap")
    bands = wave_period_bands([(source[h], source[p]) for h, p in partitions], shape=shape)
    origin = f"derived from the ERA5 wave partitions ({shape} spectral shape)"
    spectrum = auxiliary.get("wave_spectrum") if use_spectrum else None
    if spectrum:
        try:
            from_spectrum = spectrum_bands(selected, spectrum, workdir)
            bands = {name: from_spectrum[name].where(band.notnull()) for name, band in bands.items()}
            origin = "integrated from the ERA5 2D wave spectrum (param 140251, CDS reanalysis-era5-complete)"
        except Exception as error:   # no CDS key, network, queue: keep the partition approximation
            logging.warning(f"ERA5 wave spectrum not available ({error}); period bands {origin}")
    for code, spec in wanted.items():
        band = bands[spec["name"]].astype("float32")
        band.attrs = dict(long_name=missing[code]["long_name"], units=missing[code]["units"], source=origin)
        selected[spec["name"]] = band.transpose(*selected["sst"].dims) if "sst" in selected else band
    remaining = {code: spec for code, spec in missing.items() if code not in wanted}
    logging.info(f"Wave period bands {sorted(spec['name'] for spec in wanted.values())}: {origin}")
    return selected, remaining or None


def main() -> None:

    # Read config
    args = parse_arguments()
    config = read_config(args.config)

    _INI_DATA_PATH  = config.get('INI_DATA_PATH', "")
    _START_TIME     = config.get("START_TIME", "")
    _END_TIME       = config.get("END_TIME", "")
    _STATIC_DATA    = config.get("STATIC_DATA", "")
    _CLIMATOLOGY_DATA = config.get("CLIMATOLOGY_DATA", "")
    _HPCROOTDIR     = config.get("HPCROOTDIR", "")
    _IC             = config.get("IC_NAME", "")
    _STD_VERSION    = config.get("STD_VERSION", "")
    _MODEL          = config.get("MODEL_NAME", "")

    # Skip download if output already exists and is non-empty
    if os.path.exists(_INI_DATA_PATH) and os.listdir(_INI_DATA_PATH):
        print(f"Output already exists at {_INI_DATA_PATH}, skipping download.")
        return

    # IC settings
    ic_card = read_ic_card(_HPCROOTDIR, _IC)
    static_card = read_ic_card(_HPCROOTDIR, 'static')
    climatology_card = read_ic_card(_HPCROOTDIR, 'climatology')
    standard_dict = read_std_version(_HPCROOTDIR, _STD_VERSION)
    standard_variables = standard_dict['variables']['data']

    # Here the specific code to retrieve ERA5 from GCS
    gcs = gcsfs.GCSFileSystem(token="anon")
    full_era5 = xr.open_zarr(gcs.get_mapper(ARCO_ERA5), chunks={"time": 1})

    # Create the mappers between model requirement and IC variables (derived ones come later)
    archived = {code: spec for code, spec in ic_card['variables'].items() if not spec.get('derived')}
    ic_names, rename_dict, long_names_dict, units_dict, missing_vars = define_ics_mappers(
        archived,
        standard_variables
        )

    # The following is a workaround for soil temperature levels - google saves them as different variable, one for each level
    # If the soil temperature variable is requested, we remove it from the normal processing and we add it later
    restore_sot = False
    if 260360 in ic_names.keys():
        del ic_names[260360]
        del rename_dict['soil_temperature']
        del long_names_dict['sot']
        del units_dict['sot']
        sol_1 = full_era5['soil_temperature_level_1'].rename('sot').sel(time=slice(_START_TIME, _END_TIME)).isel(time=[0, 6]).to_dataset().assign_coords(SoilLevel=1)
        sol_2 = full_era5['soil_temperature_level_2'].rename('sot').sel(time=slice(_START_TIME, _END_TIME)).isel(time=[0, 6]).to_dataset().assign_coords(SoilLevel=2)
        sol = xr.concat([sol_1, sol_2], dim='SoilLevel')
        restore_sot = True
    # End of workaround

    selected = (
        full_era5[list(ic_names.values())]
        .rename(rename_dict)
        .sel(time=slice(_START_TIME, _END_TIME))
        .isel(time=[0, 6])
        .pipe(reassign_long_names_units, long_names_dict, units_dict)
        .pipe(check_pressure_levels, ic_card, standard_dict['pressure_levels'])
        .compute()
        )

    if restore_sot:
        selected = xr.merge([selected, sol])

    # Adjust longitudes to -0 - 360
    selected['longitude'] = selected['longitude'] % 360
    selected = selected.sortby('longitude')

    # DERIVED WAVE FIELDS (period bands from the wave partitions)
    workdir = os.path.dirname(os.path.abspath(_INI_DATA_PATH)) if _INI_DATA_PATH else None
    if workdir:
        os.makedirs(workdir, exist_ok=True)
    selected, missing_vars = derive_wave_bands(full_era5, selected, ic_card, missing_vars, workdir,
                                               use_spectrum=model_uses_wave_bands(_HPCROOTDIR, _MODEL, ic_card))

    # FALLBACK FOR STATIC VARIABLES
    remaining = missing_vars
    if missing_vars is not None:

        ic_names_static, rename_dict_static, long_names_dict_static, units_dict_static, missing_vars_static = define_ics_mappers(
            static_card['variables'],
            missing_vars
        )

        static_ds = xr.open_dataset(_STATIC_DATA)
        static_vars_present = [v for v in ic_names_static.values() if v in static_ds]
        static_dataset = (
            (static_ds[static_vars_present])
            .rename({k: v for k, v in rename_dict_static.items() if k in static_vars_present})
            .pipe(reassign_long_names_units, long_names_dict_static, units_dict_static)
            .compute()
        )

        # Align by coordinate value: the static file runs south to north, ERA5 north to south. Overwriting
        # the coordinates (as before) stored orog, lsm, slor, sdor and slt upside down.
        static_dataset = align_support_grid(static_dataset, selected)

        selected = (
            xr.merge([selected, static_dataset], join="exact")
        )
        remaining = missing_vars_static

        # FALLBACK FOR CLIMATOLOGY VARIABLES
        if missing_vars_static is not None:

            ic_names_climatology, rename_dict_climatology, long_names_dict_climatology, units_dict_climatology, missing_vars_climatology = define_ics_mappers(
                climatology_card['variables'],
                missing_vars_static,
            )

            climatology_dataset = (
                xr.open_dataset(_CLIMATOLOGY_DATA)[list(ic_names_climatology.values())]
                .rename(rename_dict_climatology)
                .isel(hour=slice(0, 2))
                .rename({'hour': 'time'})
                .pipe(reassign_long_names_units, long_names_dict_climatology, units_dict_climatology)
                .compute()
            )

            climatology_dataset['time'] = selected['time']

            selected = (
                xr.merge([selected, climatology_dataset], join="exact")
            )
            remaining = missing_vars_climatology

    # Optional variables of the standard (wave fields) may have no source; required ones must.
    remaining = drop_optional_missing(remaining, standard_variables)
    if remaining:
        raise ValueError(f"No ERA5/static/climatology source for variable IDs: {sorted(remaining)}")

    # Final part - Savimg in zarr
    final = selected.chunk({"time": 1})        # Chunking by time for efficient access

    shutil.rmtree(                          # Remove existing data if any - avoid conflicts
        _INI_DATA_PATH,
        ignore_errors=True)

    final.to_zarr(                          # Save to zarr format - using version 2
        f"{_INI_DATA_PATH}",                # Zarr version 3 has some issues with BytesBytesCodec
        mode="w",                           # See https://github.com/pydata/xarray/issues/10032 as reference
        zarr_format=2)

if __name__ == "__main__":
    main()
