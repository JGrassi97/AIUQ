#!/usr/bin/env python3
"""
Write or check aifs_grid.txt, the CDO description of the reduced Gaussian grid N320 of AIFS (542,080 points).

    python3 runscripts/build_aifs_grid.py --output <SUPPORT_FOLDER>/aifs_grid.txt [--replace]
    python3 runscripts/build_aifs_grid.py --check  <SUPPORT_FOLDER>/aifs_grid.txt

The POSTPROCESS job of AIFS gives this file to ``cdo -setgrid``. The grid is computed: its 640 latitudes are the
Gauss-Legendre ones, the points per row are the ECMWF definition of N320 (``pl`` of the ecCodes sample
reduced_gg_pl_320_grib2), and a row with n points has longitudes 360 k / n. Points go from north to south and
eastwards from Greenwich, as in the output of AIFS.

Needs Python 3.8 or newer and nothing else. Exit codes: 0 done or valid, 1 failed or not valid, 2 wrong arguments.
"""

# Built-in/Generics
import argparse
import math
import os
import sys
from decimal import Decimal, localcontext

N = 320                  # rows between a pole and the equator
# Points of each row from the north pole to the equator; the southern hemisphere mirrors them.
POINTS = (
    18, 25, 36, 40, 45, 50, 60, 64, 72, 72, 75, 81, 90, 96, 100, 108, 120, 120, 125, 135, 144, 144, 150, 160,
    180, 180, 180, 192, 192, 200, 216, 216, 216, 225, 240, 240, 240, 250, 256, 270, 270, 288, 288, 288, 300,
    300, 320, 320, 320, 324, 360, 360, 360, 360, 360, 360, 375, 375, 384, 384, 400, 400, 405, 432, 432, 432,
    432, 450, 450, 450, 480, 480, 480, 480, 480, 486, 500, 500, 500, 512, 512, 540, 540, 540, 540, 540, 576,
    576, 576, 576, 576, 576, 600, 600, 600, 600, 640, 640, 640, 640, 640, 640, 640, 648, 648, 675, 675, 675,
    675, 720, 720, 720, 720, 720, 720, 720, 720, 720, 729, 750, 750, 750, 750, 768, 768, 768, 768, 800, 800,
    800, 800, 800, 800, 810, 810, 864, 864, 864, 864, 864, 864, 864, 864, 864, 864, 864, 900, 900, 900, 900,
    900, 900, 900, 900, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 972, 972, 1000,
    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1024, 1024, 1024, 1024, 1024, 1024, 1080, 1080, 1080, 1080, 1080,
    1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125,
    1125, 1125, 1125, 1125, 1125, 1152, 1152, 1152, 1152, 1152, 1152, 1152, 1152, 1152, 1200, 1200, 1200, 1200,
    1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1215, 1215, 1215, 1215,
    1215, 1215, 1215, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280,
)
TOLERANCE = 1e-9         # degrees, for --check


def gaussian_latitudes(n):
    """The 2n Gauss-Legendre latitudes in degrees, north to south.

    The roots of the Legendre polynomial are refined with 30 digits: near the poles a double loses some in asin.
    """
    order = 2 * n
    north = []
    with localcontext() as context:
        context.prec = 30
        steps = [(Decimal(2 * k - 1) / k, Decimal(k - 1) / k) for k in range(1, order + 1)]
        for i in range(1, n + 1):
            x = Decimal(math.cos(math.pi * (i - 0.25) / (order + 0.5)))
            for _ in range(10):
                previous, value = Decimal(0), Decimal(1)
                for a, b in steps:
                    previous, value = value, a * x * value - b * previous
                step = value * (x * x - 1) / (order * (x * value - previous))
                x -= step
                if abs(step) < Decimal("1e-20"):
                    break
            else:
                raise ArithmeticError("no convergence for the Gaussian latitude %d" % i)
            north.append(math.degrees(math.atan2(x, (1 - x * x).sqrt())))
    return north + [-lat for lat in reversed(north)]


def rows():
    """[(latitude, [longitudes])] of N320, north to south."""
    points = POINTS + POINTS[::-1]
    return [(lat, [360 * k / n for k in range(n)]) for lat, n in zip(gaussian_latitudes(N), points)]


def write(path):
    grid = rows()
    with open(path, "w", encoding="ascii") as handle:
        handle.write("# Reduced Gaussian grid N320 of AIFS, written by runscripts/build_aifs_grid.py of AIUQ\n"
                     "gridtype = unstructured\ngridsize = %d\nxname = lon\nyname = lat\n"
                     "xunits = degrees_east\nyunits = degrees_north\n" % sum(len(lons) for _, lons in grid))
        # one line per row of the grid; repr gives back the same double
        handle.write("xvals = " + "\n".join(" ".join(map(repr, lons)) for _, lons in grid) + "\n")
        handle.write("yvals = " + "\n".join(" ".join([repr(lat)] * len(lons)) for lat, lons in grid) + "\n")


def read(path):
    """{key: value} of a CDO grid description; xvals and yvals are lists of numbers."""
    found, key = {}, None
    with open(path, encoding="ascii") as handle:
        for line in handle:
            line = line.split("#")[0].strip()
            if "=" in line:
                key, line = (part.strip() for part in line.split("=", 1))
                found[key] = []
            if line and key is None:
                raise ValueError("it does not start with 'key = value'")
            if line:
                found[key].extend(line.split())
    return {key: [float(v) for v in values] if key in ("xvals", "yvals") else " ".join(values).strip('"')
            for key, values in found.items()}


def check(path):
    """Problems of a grid description, as a list of sentences; empty if it is N320."""
    try:
        found = read(path)
    except (OSError, ValueError) as error:
        return ["it cannot be read as a CDO grid description: %s" % error]
    grid = rows()
    size = sum(len(lons) for _, lons in grid)
    problems = []
    for key, value in (("gridtype", "unstructured"), ("gridsize", str(size)),
                       ("xunits", "degrees_east"), ("yunits", "degrees_north")):
        if found.get(key) != value:
            problems.append("%s is %s instead of %s" % (key, found.get(key), value))
    expected = {"xvals": [lon for _, lons in grid for lon in lons],
                "yvals": [lat for lat, lons in grid for _ in lons]}
    for key, values in expected.items():
        have = found.get(key, [])
        if len(have) != size:
            problems.append("%s has %d values instead of %d" % (key, len(have), size))
            continue
        largest = max(abs(a - b) for a, b in zip(have, values))
        if not largest <= TOLERANCE:
            problems.append("%s differs from N320 by up to %g degrees" % (key, largest))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write or check aifs_grid.txt, the N320 grid of AIFS for CDO.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--output", metavar="FILE", help="file to write")
    what.add_argument("--check", metavar="FILE", help="existing file to check; nothing is written")
    parser.add_argument("--replace", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args(argv)

    path = args.check or args.output
    if args.output:
        if os.path.lexists(path) and not args.replace:
            print("%s exists and was left as it is (--replace overwrites it)" % path, file=sys.stderr)
            return 1
        part = path + ".part"
        try:
            write(part)
            problems = check(part)
            if not problems and os.path.lexists(path) and not args.replace:
                problems = ["%s appeared in the meantime and was left as it is" % path]
            if not problems:
                os.replace(part, path)
        except OSError as error:
            problems = [str(error)]
        finally:
            if os.path.lexists(part):
                os.remove(part)
    else:
        problems = check(path)
    for problem in problems:
        print("NOT VALID: %s" % problem, file=sys.stderr)
    if not problems:
        print("%s: reduced Gaussian grid N320, %d points" % (path, 2 * sum(POINTS)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
