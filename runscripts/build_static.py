"""
Build or check AIUQ-static.nc, the constant fields that complete the initial conditions of every source.

    python3 build_static.py --output <SUPPORT_FOLDER>/static/AIUQ-static.nc [--date 2026-01-23T06] [--replace]
    python3 build_static.py --check  <SUPPORT_FOLDER>/static/AIUQ-static.nc

Runs in image_era.sif or image_eerie.sif, with HTTPS access to storage.googleapis.com (or, for the first source,
to the AWS mirror). It downloads about 2.5 MB, anonymously:

- lsm, sdor, slor, z: ECMWF Open Data, operational IFS at 0.25 degrees, step 0 of one run. The date is fixed, so that
  two builds give the same values: the orography and the mask change with the IFS cycles.
- slt: ERA5 soil type, constant in time, one hour of ARCO ERA5 (Open Data does not have it).

The grid is the one of the file always used by AIUQ: latitudes -90..90, longitudes 0..359.75. The file is checked
before it gets its name: grid, missing values, ranges, and the orientation of every field against the land-sea mask.

Exit codes: 0 done or valid, 1 failed or not valid, 2 wrong arguments.
"""

# Built-in/Generics
import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

# Third party
import eccodes
import netCDF4
import numcodecs
import numpy as np

OPEN_DATA = ("https://storage.googleapis.com/ecmwf-open-data",
             "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com")
ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
DATE = datetime(2026, 1, 23, 6)
ERA5_START, ERA5_TIME = datetime(1900, 1, 1), datetime(2020, 1, 1)      # origin of the store, hour that is read

LATITUDE = np.linspace(-90, 90, 721)
LONGITUDE = np.arange(1440) * 0.25
ATTRIBUTES = {
    "lsm": {"long_name": "Land-sea mask", "standard_name": "land_area_fraction", "units": "1"},
    "sdor": {"long_name": "Standard deviation of sub-gridscale orography", "units": "m"},
    "slor": {"long_name": "Slope of sub-gridscale orography", "units": "1"},
    "z": {"long_name": "Geopotential at the surface", "standard_name": "geopotential", "units": "m2 s-2"},
    "slt": {"long_name": "Soil type", "units": "1",
            "comment": "0 water, 1 coarse, 2 medium, 3 medium fine, 4 fine, 5 very fine, 6 organic, 7 tropical organic"},
}
# (lowest, highest) value allowed, and the value that the maximum must reach (wrong units, empty field)
RANGES = {"lsm": (0, 1, 0.99), "sdor": (0, 3000, 300), "slor": (0, 1, 0.05), "z": (-6000, 70000, 40000), "slt": (0, 7, 6)}
# Open land and open sea far from any coast: the longitudes of the mask start from Greenwich, eastwards
PLACES = {"Sahara": (23, 10, 1), "Amazon": (-5, 300, 1), "Siberia": (60, 100, 1), "Australia": (-25, 135, 1),
          "Pacific": (0, 200, 0), "South Atlantic": (-30, 345, 0), "Indian Ocean": (-30, 80, 0)}
ATTEMPTS, TIMEOUT, RETRY_WAIT = 4, 60, 5


class BuildError(Exception):
    """The file could not be built; the message says why."""


# Download ===================================================================================================

def fetch(url, start=None, length=None):
    """The content of an address, or `length` bytes of it from `start`."""
    request = urllib.request.Request(url, headers={"User-Agent": "support-folder-setup"})
    if length:
        request.add_header("Range", "bytes=%d-%d" % (start, start + length - 1))
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(RETRY_WAIT * 2 ** (attempt - 1))
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                if length and response.status != 206:
                    raise BuildError("%s does not give a part of the file" % url)
                content = response.read()
            if length and len(content) != length:
                raise http.client.HTTPException("%d bytes instead of %d" % (len(content), length))
            return content
        except urllib.error.HTTPError as error:
            problem = "HTTP error %d" % error.code
            if error.code != 429 and error.code < 500:
                break
        except (OSError, http.client.HTTPException) as error:          # URLError and time-outs are OSError
            problem = str(error) or type(error).__name__
    raise BuildError("%s: %s" % (url, problem))


# Sources ====================================================================================================

def decode_grib(message, name, date):
    """Field of a GRIB message on the grid of the file, after checking that it is the requested one."""
    handle = None
    try:
        handle = eccodes.codes_new_from_message(message)
        expected = {"shortName": name, "dataDate": int(date.strftime("%Y%m%d")), "dataTime": date.hour * 100, "step": 0,
                    "gridType": "regular_ll", "Ni": 1440, "Nj": 721, "latitudeOfFirstGridPointInDegrees": 90.0,
                    "latitudeOfLastGridPointInDegrees": -90.0, "iScansNegatively": 0, "jPointsAreConsecutive": 0}
        found = {key: eccodes.codes_get(handle, key) for key in expected}
        if found != expected:
            raise BuildError("%s: unexpected GRIB message, %s instead of %s" % (name, found, expected))
        first = eccodes.codes_get(handle, "longitudeOfFirstGridPointInDegrees")     # 180 in Open Data
        eccodes.codes_set(handle, "missingValue", 1e30)
        values = eccodes.codes_get_values(handle).reshape(721, 1440)
    except eccodes.CodesInternalError as error:
        raise BuildError("%s: not a valid GRIB message (%s)" % (name, error))
    finally:
        if handle is not None:
            eccodes.codes_release(handle)
    values = np.where(values == 1e30, np.nan, values)
    return np.roll(values[::-1], int(round(first / 0.25)), axis=1)


def open_data_fields(date):
    """({name: field}, address) of lsm, sdor, slor and z of an IFS run, from the first archive that answers."""
    names = ("lsm", "sdor", "slor", "z")
    stream = "oper" if date.hour in (0, 12) else "scda"
    path = date.strftime(f"/%Y%m%d/%Hz/ifs/0p25/{stream}/%Y%m%d%H0000-0h-{stream}-fc")
    problems = []
    for archive in OPEN_DATA:
        url = archive + path
        try:
            index = [json.loads(line) for line in fetch(url + ".index").decode().splitlines() if line.strip()]
            fields = {}
            for name in names:
                entries = [e for e in index if e.get("param") == name and e.get("levtype") == "sfc"]
                if len(entries) != 1:
                    raise BuildError("%s.index has %d fields '%s' instead of 1" % (url, len(entries), name))
                message = fetch(url + ".grib2", entries[0]["_offset"], entries[0]["_length"])
                fields[name] = decode_grib(message, name, date)
            return fields, url + ".grib2"
        except (BuildError, ValueError, KeyError) as error:
            problems.append(str(error))
            print("WARNING: %s" % error, file=sys.stderr, flush=True)
    raise BuildError("no archive of ECMWF Open Data has the fields:\n  " + "\n  ".join(problems))


def soil_type():
    """(field, address) of the ERA5 soil type: one chunk (one hour) of the Zarr store, read without zarr."""
    meta = json.loads(fetch(ERA5 + "/soil_type/.zarray"))
    if (meta["zarr_format"], meta["chunks"], meta["order"], meta["filters"]) != (2, [1, 721, 1440], "C", None):
        raise BuildError("the layout of soil_type in %s has changed: %s" % (ERA5, meta))
    url = "%s/soil_type/%d.0.0" % (ERA5, (ERA5_TIME - ERA5_START).total_seconds() // 3600)
    content = numcodecs.get_codec(meta["compressor"]).decode(fetch(url))
    values = np.frombuffer(content, dtype=meta["dtype"]).reshape(721, 1440)
    # ERA5 runs from north to south. The file used until 2026 had this field without the flip: upside down.
    return values[::-1].astype("f4"), url


# File =======================================================================================================

def write(path, fields, sources, date):
    with netCDF4.Dataset(path, "w", format="NETCDF4") as out:
        out.setncatts({
            "Conventions": "CF-1.8",
            "title": "Constant fields for the initial conditions of AIUQ",
            "source": "lsm, sdor, slor, z: ECMWF Open Data, operational IFS, %s UTC, step 0. slt: ERA5 soil type "
                      "(ARCO ERA5, constant in time)" % date.strftime("%Y-%m-%d %H"),
            "open_data_date": date.strftime("%Y-%m-%dT%H:00:00Z"),
            "license": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) for both sources",
            "attribution": "Contains ECMWF Open Data, copyright European Centre for Medium-Range Weather Forecasts "
                           "(ECMWF), www.ecmwf.int. Contains modified Copernicus Climate Change Service information "
                           "%d (ERA5, https://doi.org/10.24381/cds.adbb2d47). Fields selected and put on a common grid "
                           "order. Neither ECMWF nor the European Commission is responsible for any use of this "
                           "information." % date.year,
            "history": "Written by runscripts/build_static.py of AIUQ",
        })
        for name, values, units in (("latitude", LATITUDE, "degrees_north"), ("longitude", LONGITUDE, "degrees_east")):
            out.createDimension(name, values.size)
            axis = out.createVariable(name, "f8", (name,))
            axis.setncatts({"standard_name": name, "long_name": name, "units": units})
            axis[:] = values
        for name, values in fields.items():
            variable = out.createVariable(name, values.dtype, ("latitude", "longitude"), zlib=True, complevel=4,
                                          fill_value=np.nan)
            variable.setncatts({**ATTRIBUTES[name], "source": sources[name]})
            variable[:] = values


def check_fields(fields):
    """Problems of the fields, on the grid of the file: missing values, ranges, orientation."""
    problems = []
    for name, (low, high, reached) in RANGES.items():
        values = fields[name]
        if not np.isfinite(values).all():
            problems.append("%s has %d missing values" % (name, np.count_nonzero(~np.isfinite(values))))
        elif values.min() < low or values.max() > high or values.max() < reached:
            problems.append("%s has values from %g to %g: not plausible" % (name, values.min(), values.max()))
    # ERA5 has 2.00003 for 2: the GRIB packing. The values are kept as published.
    if not problems and (abs(fields["slt"] - np.round(fields["slt"])) > 1e-3).any():
        problems.append("slt has values that are not soil types (0 to 7)")
    if problems:
        return problems

    lsm = fields["lsm"]
    antarctica, arctic = lsm[LATITUDE <= -85].mean(), lsm[LATITUDE >= 85].mean()
    if not (antarctica > 0.9 and arctic < 0.1):
        problems.append("lsm is not south to north: land fraction %.2f south of 85S and %.2f north of 85N"
                        % (antarctica, arctic))
    wrong = [place for place, (lat, lon, land) in PLACES.items()
             if (lsm[int((lat + 90) * 4), int(lon * 4)] > 0.5) != bool(land)]
    if wrong:
        problems.append("lsm has land and sea exchanged in: " + ", ".join(wrong))
    if problems:
        return problems                                 # the mask is the reference of the other fields

    # Every field is larger over land: its correlation with the mask is highest the right way round.
    def correlation(values):
        return np.corrcoef(values.ravel(), lsm.ravel())[0, 1]

    for name in ("sdor", "slor", "z", "slt"):
        values = fields[name]
        turned = {"upside down (north and south exchanged)": values[::-1],
                  "mirrored (east and west exchanged)": values[:, ::-1],
                  "shifted by 180 degrees of longitude": np.roll(values, 720, axis=1)}
        scores = {how: correlation(field) for how, field in turned.items()}
        best = max(scores, key=scores.get)
        stored = correlation(values)
        if stored < scores[best]:
            problems.append("%s is %s: correlation with lsm %.2f as stored, %.2f once corrected"
                            % (name, best, stored, scores[best]))
        elif stored < 0.3:
            problems.append("%s does not follow lsm: correlation %.2f" % (name, stored))
    agreement = ((fields["slt"] > 0) == (lsm > 0.5)).mean()
    if agreement < 0.97 and not any(problem.startswith("slt") for problem in problems):
        problems.append("slt has soil where lsm has land in only %.1f%% of the points" % (100 * agreement))
    return problems


def check(path):
    """Problems of a static file, as a list of sentences; empty if it is valid."""
    try:
        with netCDF4.Dataset(path) as source:
            absent = [name for name in ("latitude", "longitude", *RANGES) if name not in source.variables]
            if absent:
                return ["without " + ", ".join(absent)]
            for name, values in (("latitude", LATITUDE), ("longitude", LONGITUDE)):
                if source[name].shape != values.shape or not np.allclose(source[name][:], values, rtol=0, atol=1e-6):
                    return ["%s is not %g to %g every 0.25 degrees" % (name, values[0], values[-1])]
            wrong = [name for name in RANGES if source[name].dimensions != ("latitude", "longitude")]
            if wrong:
                return ["dimensions other than (latitude, longitude): " + ", ".join(wrong)]
            fields = {name: np.ma.filled(source[name][:].astype("f8"), np.nan) for name in RANGES}
    except (OSError, RuntimeError) as error:
        return ["it cannot be read: %s" % error]
    return check_fields(fields)


def build(path, date, replace):
    """Write the file with a temporary name and rename it after the check."""
    if os.path.lexists(path) and not replace:
        raise BuildError("%s exists and was left as it is (--replace overwrites it)" % path)
    fields, url = open_data_fields(date)
    sources = dict.fromkeys(fields, url)
    fields["slt"], sources["slt"] = soil_type()
    part = path + ".part"
    try:
        write(part, fields, sources, date)
        problems = check(part)
        if problems:
            raise BuildError("the result is not valid and was not installed: " + "; ".join(problems))
        if os.path.lexists(path) and not replace:
            raise BuildError("%s appeared in the meantime and was left as it is" % path)
        os.replace(part, path)
    finally:
        if os.path.lexists(part):
            os.remove(part)


def run_date(text):
    date = datetime.strptime(text, "%Y-%m-%dT%H")
    if date.hour % 6:
        raise ValueError(text)
    return date


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build or check AIUQ-static.nc.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--output", metavar="FILE", help="file to write")
    what.add_argument("--check", metavar="FILE", help="existing file to check; nothing is written")
    parser.add_argument("--date", type=run_date, default=DATE, metavar="YYYY-MM-DDTHH",
                        help="IFS run of lsm, sdor, slor and z, at 00, 06, 12 or 18 UTC (default %s)"
                             % DATE.strftime("%Y-%m-%dT%H"))
    parser.add_argument("--replace", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args(argv)
    if args.check:
        problems = check(args.check)
        for problem in problems:
            print("NOT VALID: %s" % problem, file=sys.stderr)
        if not problems:
            print("%s: grid, values and orientation are right" % args.check)
        return 1 if problems else 0
    try:
        build(args.output, args.date, args.replace)
    except (BuildError, OSError) as error:
        print("FAILED: %s" % error, file=sys.stderr)
        return 1
    print("%s: written and checked" % args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
