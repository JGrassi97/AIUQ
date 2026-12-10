"""Extract the small fields behind the README figures from three AIUQ forecasts.

Run where the output store is readable (felipe or mafalda), with xarray and netCDF4:

    python extract_readme_data.py OUT.npz STORE/aifs_exp STORE/aurora_exp STORE/neuralgcm_exp \
        --valid-map 2026-12-15T00 --valid-spread 2026-12-18T00

Each experiment folder is an AIUQ store folder (outputs/<var>/<member>/*.nc). The result is a few MB:
  - T850 and Z850 of member 1 over Europe at --valid-map,
  - T850 of every member at Turin, every output step,
  - the standard deviation of T850 across members on a 1° global grid at --valid-spread.
Then draw the figures on the laptop with readme_figures.py.
"""

import argparse
import glob
import os

import numpy as np
import xarray as xr

EUROPE = dict(lat=(30, 72), lon=(-30, 45))
TURIN = (45.07, 7.69)


def open_var(exp, var, member):
    files = sorted(glob.glob(os.path.join(exp, "outputs", var, str(member), "*.nc")))
    if not files:
        raise SystemExit(f"no {var} files for member {member} in {exp}")
    ds = xr.open_mfdataset(files, combine="by_coords") if len(files) > 1 else xr.open_dataset(files[0])
    return ds[var].sel(level=850)


def members(exp):
    return sorted(int(m) for m in os.listdir(os.path.join(exp, "outputs", "t")) if m.isdigit())


def to_180(da):
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180)
    return da.sortby("longitude").sortby("latitude")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("experiments", nargs=3, help="AIFS, Aurora and NeuralGCM store folders, in this order")
    ap.add_argument("--valid-map", required=True)
    ap.add_argument("--valid-spread", required=True)
    a = ap.parse_args()

    res = {}
    for key, exp in zip(["aifs", "aurora", "neuralgcm"], a.experiments):
        t1 = to_180(open_var(exp, "t", 1))
        z1 = to_180(open_var(exp, "z", 1))
        box = dict(latitude=slice(*EUROPE["lat"]), longitude=slice(*EUROPE["lon"]))
        res[f"{key}_t_map"] = (t1.sel(valid_time=a.valid_map).sel(**box) - 273.15).values.astype("f4")
        z = z1.sel(valid_time=a.valid_map).sel(**box)
        if "s" in str(z1.attrs.get("units", "m2 s-2")):  # geopotential in m2 s-2 -> height in m
            z = z / 9.80665
        res[f"{key}_z_map"] = z.values.astype("f4")
        res[f"{key}_map_lat"] = t1.sel(**box).latitude.values
        res[f"{key}_map_lon"] = t1.sel(**box).longitude.values

        series, fields = [], []
        for m in members(exp):
            t = to_180(open_var(exp, "t", m))
            series.append((t.sel(latitude=TURIN[0], longitude=TURIN[1], method="nearest") - 273.15).values)
            fields.append(t.sel(valid_time=a.valid_spread).coarsen(latitude=4, longitude=4, boundary="trim").mean().values)
            if m == 1:
                res[f"{key}_time"] = t.valid_time.values.astype("datetime64[m]").astype("int64")
                res[f"{key}_init"] = np.datetime64(str(t.time.values), "m").astype("int64")
                g = t.coarsen(latitude=4, longitude=4, boundary="trim").mean()
                res["spread_lat"], res["spread_lon"] = g.latitude.values, g.longitude.values
        n = min(len(s) for s in series)
        res[f"{key}_turin"] = np.array([s[:n] for s in series], dtype="f4")
        res[f"{key}_time"] = res[f"{key}_time"][:n]
        res[f"{key}_spread"] = np.std(np.array(fields), axis=0, ddof=0).astype("f4")
        res[f"{key}_exp"] = os.path.basename(os.path.normpath(exp))[:4]
        print(key, exp, "members", len(series))

    res["valid_map"] = a.valid_map
    res["valid_spread"] = a.valid_spread
    np.savez_compressed(a.out, **res)
    print("wrote", a.out, os.path.getsize(a.out) // 1024, "kB")


if __name__ == "__main__":
    main()
