"""
Ocean-wave helpers for the AIUQ-st wave variables (type ``wave``, AIUQ-st v100).

- Mean wave direction is a circular quantity: the AIFS v2 checkpoints take and return it as
  cos/sin components (``cos_mwd``/``sin_mwd``, the anemoi ``cos_sin_mean_wave_direction`` filter).
- The significant wave heights per period band (h1012 ... h2530) are not archived in ERA5. The
  preferred way is to integrate the ERA5 2D wave spectrum over each band (``bands_from_spectrum``,
  spectra fetched by ``AIUQst_lib.era5_spectra``). Without the spectrum they are approximated from
  the wave partitions (``wave_period_bands``): each partition's energy (H**2) is spread over the
  bands with a JONSWAP spectrum of the same mean period (``shape="jonswap"``), or put whole in the
  band of its mean period (``shape="narrow"``, the method of AIUQ <= 1.0, kept for reproducibility;
  it leaves most of the ocean without energy and puts spurious long swell in the 21-30 s bands).
"""

# Third party
import numpy as np
import xarray as xr

# Period bands (s) of the ECMWF parameters 140114-140119, lower bound inclusive. The upper bound
# is exclusive except for the last band, so that every period between 10 s and 30 s falls in
# exactly one band.
WAVE_PERIOD_BANDS = {
    "h1012": (10.0, 12.0),
    "h1214": (12.0, 14.0),
    "h1417": (14.0, 17.0),
    "h1721": (17.0, 21.0),
    "h2125": (21.0, 25.0),
    "h2530": (25.0, 30.0),
}


def direction_to_cos_sin(direction):
    """Degrees (true) -> (cos, sin) components. Works on numpy arrays and DataArrays."""
    radians = np.deg2rad(direction)
    return np.cos(radians), np.sin(radians)


def cos_sin_to_direction(cos_component, sin_component):
    """(cos, sin) components -> degrees in [0, 360). Works on numpy arrays and DataArrays."""
    return np.rad2deg(np.arctan2(sin_component, cos_component)) % 360.0


# Frequencies (Hz) of the ERA5 wave spectrum (param 140251): 30 bins, geometric with ratio 1.1.
ERA5_SPECTRUM_FREQUENCIES = 0.03453 * 1.1 ** np.arange(30)


def _bin_edges(frequencies):
    """Edges of geometric frequency bins centred (in log) on ``frequencies``."""
    frequencies = np.asarray(frequencies, dtype="f8")
    ratio = np.sqrt(frequencies[1] / frequencies[0])
    return frequencies / ratio, frequencies * ratio


def bands_from_spectrum(energy, frequencies=ERA5_SPECTRUM_FREQUENCIES, bands=WAVE_PERIOD_BANDS) -> dict:
    """Significant wave height per period band from a 1D (direction-integrated) wave spectrum.

    ``energy`` has the frequency on the first axis (m2 s, i.e. m2/Hz) and any shape after it.
    H_band = 4 sqrt(sum_f E(f) * w_f), w_f the width of the part of frequency bin f that lies in
    [1/T_hi, 1/T_lo]. Returns ``{band_name: height}`` as numpy arrays (NaN where ``energy`` is NaN).
    """
    energy = np.asarray(energy, dtype="f8")
    low, high = _bin_edges(frequencies)
    result = {}
    for name, (t_low, t_high) in bands.items():
        overlap = np.clip(np.minimum(high, 1.0 / t_low) - np.maximum(low, 1.0 / t_high), 0.0, None)
        result[name] = 4.0 * np.sqrt(np.tensordot(overlap, energy, axes=(0, 0)))
    return result


def _jonswap(frequency, peak, gamma):
    sigma = np.where(frequency <= peak, 0.07, 0.09)
    return (frequency ** -5 * np.exp(-1.25 * (peak / frequency) ** 4)
            * gamma ** np.exp(-(frequency - peak) ** 2 / (2 * sigma ** 2 * peak ** 2)))


_SHAPE_TABLES = {}


def _band_fractions(gamma, bands):
    """Energy fraction per band of a JONSWAP spectrum, tabulated against its mean period Tm-1,0."""
    key = (gamma, tuple(bands.items()))
    if key not in _SHAPE_TABLES:
        frequency = np.linspace(0.01, 1.0, 20000)
        mean_periods, fractions = [], []
        for peak_period in np.linspace(1.5, 40.0, 800):
            spectrum = _jonswap(frequency, 1.0 / peak_period, gamma)
            total = spectrum.sum()
            mean_periods.append((spectrum / frequency).sum() / total)
            fractions.append([spectrum[(frequency >= 1.0 / high) & (frequency <= 1.0 / low)].sum() / total
                              for low, high in bands.values()])
        _SHAPE_TABLES[key] = (np.array(mean_periods), np.array(fractions))
    return _SHAPE_TABLES[key]


def wave_period_bands(partitions, bands=WAVE_PERIOD_BANDS, shape="narrow",
                      gamma_wind=3.3, gamma_swell=7.0) -> dict:
    """Significant wave height per period band from wave partitions.

    ``partitions`` is a list of ``(height, period)`` pairs (DataArrays or arrays with the same
    shape): wind waves first, then the swell partitions; periods are mean periods (Tm-1,0, as in
    ERA5). With ``shape="narrow"`` each partition's energy H**2 goes to the band containing its
    mean period. With ``shape="jonswap"`` it is spread over the bands as a JONSWAP spectrum with
    the same mean period (peak enhancement ``gamma_wind`` for the first partition, ``gamma_swell``
    for the others). The band height is sqrt of the summed energy. Points where every partition
    is undefined (land) stay NaN; partitions with no energy count as zero.

    Returns ``{band_name: height}`` with the type of the inputs.
    """
    if shape not in ("narrow", "jonswap"):
        raise ValueError(f"Unknown band shape {shape!r}")
    if not partitions:
        raise ValueError("At least one wave partition is required")
    last = list(bands)[-1]
    result = {}
    any_defined = None
    for height, _ in partitions:
        defined = height.notnull() if isinstance(height, xr.DataArray) else np.isfinite(height)
        any_defined = defined if any_defined is None else (any_defined | defined)
    for index, (name, (low, high)) in enumerate(bands.items()):
        energy = None
        for number, (height, period) in enumerate(partitions):
            finite = (height.notnull() if isinstance(height, xr.DataArray) else np.isfinite(height))
            if shape == "narrow":
                if name == last:
                    inside = (period >= low) & (period <= high)
                else:
                    inside = (period >= low) & (period < high)
                weight = xr.where(inside, 1.0, 0.0) if isinstance(period, xr.DataArray) else np.where(inside, 1.0, 0.0)
            else:
                mean_periods, fractions = _band_fractions(gamma_wind if number == 0 else gamma_swell, bands)
                filled = period.fillna(5.0) if isinstance(period, xr.DataArray) else np.where(np.isfinite(period), period, 5.0)
                weight = np.interp(np.asarray(filled), mean_periods, fractions[:, index])
                if isinstance(period, xr.DataArray):
                    weight = period.copy(data=weight)
                finite = finite & (period.notnull() if isinstance(period, xr.DataArray) else np.isfinite(period))
            contribution = xr.where(finite, height ** 2 * weight, 0.0) if isinstance(height, xr.DataArray) \
                else np.where(finite, height ** 2 * weight, 0.0)
            energy = contribution if energy is None else energy + contribution
        band = np.sqrt(energy)
        if isinstance(band, xr.DataArray):
            band = band.where(any_defined)
            band.name = name
            band.attrs = {
                "derivation": ("sqrt(sum of H**2 of the wave partitions whose mean period lies in the band)"
                               if shape == "narrow" else
                               "sqrt(sum over the wave partitions of H**2 times the band fraction of a JONSWAP "
                               "spectrum with the partition's mean period)"),
                "period_band_s": [low, high],
            }
        else:
            band = np.where(any_defined, band, np.nan)
        result[name] = band
    return result
