"""Scorecard metrics from an AIUQ experiment in an output store, verified against ERA5 daily means.

Runs on felipe (reads /data read-only). Only Z500 can be verified: ERA5 Z500 daily means 1940-2026 are on
/data/datasets/obs/ERA5/geopotential/day (CDS derived daily statistics, daily mean of 6-hourly values), the same
definition as the AIUQ daily outputs ("valid_time: mean (interval: 6 hours)"). ERA5 is sampled on the 1-degree
output grid by taking every fourth 0.25-degree point.

python extract.py <store>/<expid>_<time> out_dir
-> out_dir/metrics.json, out_dir/fields.npz
"""
import sys, json, glob, os, re, datetime as dt
import numpy as np, xarray as xr

ERA5 = "/data/datasets/obs/ERA5/geopotential/day/ERA5_geopotential_500hPa_day_{y}.nc"
G = 9.80665; CLIM_YEARS = range(1991, 2021); HALF = 7
REGIONS = {"global": (-90, 90, None), "NH extratropics": (20, 90, None), "tropics": (-20, 20, None),
           "SH extratropics": (-90, -20, None), "Europe": (35, 72, (-10, 40))}

run, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
lat = np.arange(-90, 90.1, 1.0); lon = np.arange(0, 360, 1.0); W = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360))


def mask(name):
    a, b, lo = REGIONS[name]; m = (lat[:, None] >= a) & (lat[:, None] <= b) & np.ones((1, 360), bool)
    if lo:
        l = ((lon + 180) % 360) - 180; m &= (l[None, :] >= lo[0]) & (l[None, :] <= lo[1])
    return m


MASKS = {k: mask(k) for k in REGIONS}
def am(f, k="global"):  # area mean over the last two axes
    w = W * MASKS[k]; return np.nansum(f * w, axis=(-2, -1)) / np.sum(w)


# ---- model ----
files = sorted(glob.glob(f"{run}/outputs/z/*/out-*-z.nc"))
starts = sorted({re.search(r"out-(\d{4}-\d{2}-\d{2})-", os.path.basename(f)).group(1) for f in files})
members = sorted({int(f.split("/")[-2]) for f in files})
complete = [s for s in starts if all(glob.glob(f"{run}/outputs/z/{m}/out-{s}-*-{m}-z.nc") for m in members)]
print("starts", complete, "members", members)
attrs = xr.open_dataset(files[0]).attrs
Z = {}; times = {}
for s in complete:
    arr = []
    for m in members:
        f = glob.glob(f"{run}/outputs/z/{m}/out-{s}-*-{m}-z.nc")[0]
        d = xr.open_dataset(f).z.sel(level=500)
        arr.append(d.values / G); times[s] = d.valid_time.values
    Z[s] = np.array(arr, dtype=np.float32)                       # member, day, lat, lon
ND = min(z.shape[1] for z in Z.values()); M = len(members)

# ---- ERA5: truth for the valid days and 1991-2020 climatology by calendar day ----
def era5_year(y, days):
    d = xr.open_dataset(ERA5.format(y=y)).z.isel(pressure_level=0, latitude=slice(None, None, 4), longitude=slice(None, None, 4))
    d = d.sel(valid_time=d.valid_time.dt.dayofyear.isin(days)) if days is not None else d
    return d.isel(latitude=slice(None, None, -1)) / G           # ascending latitude like the outputs

valid = sorted({str(t)[:10] for s in complete for t in times[s][:ND]})
truth = {}
for y in sorted({v[:4] for v in valid}):
    d = era5_year(int(y), None)
    for t, a in zip(d.valid_time.values, d.values):
        k = str(t)[:10]
        if k in valid: truth[k] = a.astype(np.float32)
need = sorted({dt.date.fromisoformat(v).timetuple().tm_yday for v in valid})
win = sorted({(d + o - 1) % 366 + 1 for d in need for o in range(-HALF, HALF + 1)})
stack = {}                                                       # doy -> list of fields
for y in CLIM_YEARS:
    d = era5_year(y, win)
    for t, a in zip(d.valid_time.values, d.values):
        stack.setdefault(dt.date.fromisoformat(str(t)[:10]).timetuple().tm_yday, []).append(a.astype(np.float32))
    print("clim", y, flush=True)
clim = {}
for doy in need:
    s_ = np.stack([a for o in range(-HALF, HALF + 1) for a in stack.get((doy + o - 1) % 366 + 1, [])])
    clim[doy] = dict(mean=s_.mean(0), std=s_.std(0), lo=s_.min(0), hi=s_.max(0), n=len(s_))
del stack
doy = lambda t: dt.date.fromisoformat(str(t)[:10]).timetuple().tm_yday

# ---- metrics ----
R = {k: dict(acc=[], rmse=[], spread=[], bias=[], drift=[]) for k in REGIONS}
first = []; ood_start = []; z_start = []; ood_lead = []; spr_clim = []
sq_err5 = []; var5 = []; bias2030 = []; dep2030 = []; ranks = {3: [], 7: [], 14: []}
for s in complete:
    z = Z[s][:, :ND]; em = z.mean(0); tv = [str(t)[:10] for t in times[s][:ND]]
    tru = np.stack([truth[t] for t in tv]); cm = np.stack([clim[doy(t)]["mean"] for t in tv]); cs = np.stack([clim[doy(t)]["std"] for t in tv])
    lo = np.stack([clim[doy(t)]["lo"] for t in tv]); hi = np.stack([clim[doy(t)]["hi"] for t in tv])
    fa, ta = em - cm, tru - cm; var = z.var(0, ddof=1)
    for k in REGIONS:
        w = W * MASKS[k]
        acc = [np.sum(w * fa[i] * ta[i]) / np.sqrt(np.sum(w * fa[i] ** 2) * np.sum(w * ta[i] ** 2)) for i in range(ND)]
        R[k]["acc"].append(acc); R[k]["rmse"].append(np.sqrt(am((em - tru) ** 2, k))); R[k]["spread"].append(np.sqrt(am(var, k)))
        R[k]["bias"].append(am(em - tru, k)); R[k]["drift"].append(am(em - cm, k))
    first.append(dict(start=s, members=[am(z[j] - tru).tolist() for j in range(M)], mean=am(em - tru).tolist()))
    # start: the ERA5 analysis of the start day (the initial conditions of this run) against 1991-2020
    t0 = truth[s]; c0 = clim[doy(s)]
    ood_start.append(float(am(((t0 < c0["lo"]) | (t0 > c0["hi"])).astype(float)) * 100)); z_start.append((t0 - c0["mean"]) / c0["std"])
    ood_lead.append(am(((z < lo) | (z > hi)).astype(np.float32)).mean(0) * 100)
    spr_clim.append(np.sqrt(am(var)) / np.sqrt(am(cs ** 2)))
    sq_err5.append((em[4] - tru[4]) ** 2); var5.append(var[4])
    sl = slice(19, min(30, ND)); bias2030.append((em[sl] - tru[sl]).mean(0)); dep2030.append((em[sl] - cm[sl]).mean(0))
    for L in ranks:
        if L <= ND:
            r = (z[:, L - 1] < tru[L - 1][None]).sum(0); ranks[L].append(np.bincount(r.ravel(), weights=W.ravel(), minlength=M + 1))

mean = lambda x: np.mean(np.array(x), 0)
day = np.arange(1, ND + 1)
def useful(acc):
    acc = np.asarray(acc); i = np.argmax(acc < 0.6)
    if acc[i] >= 0.6: return float(ND)
    return float(day[i - 1] + (acc[i - 1] - 0.6) / (acc[i - 1] - acc[i])) if i else 1.0
k_ = np.sqrt((M + 1) / M)
reg = {}
for k in REGIONS:
    acc = mean(R[k]["acc"]); rmse = np.sqrt(mean(np.square(R[k]["rmse"]))); spread = np.sqrt(mean(np.square(R[k]["spread"])))
    reg[k] = dict(acc=acc.tolist(), rmse=rmse.tolist(), spread=spread.tolist(), ratio=(k_ * spread / rmse).tolist(), useful=useful(acc),
                  bias=mean(R[k]["bias"]).tolist(), drift=mean(R[k]["drift"]).tolist(),
                  drift_lo=np.min(R[k]["drift"], 0).tolist(), drift_hi=np.max(R[k]["drift"], 0).tolist())

# ---- kinetic energy at 250 hPa by zonal wavenumber, 25-65 degrees in both hemispheres ----
band = (np.abs(lat) >= 25) & (np.abs(lat) <= 65); ke = {}
for L in (1, 5, 10, min(30, ND)):
    acc_ = []
    for s in complete:
        for m in members:
            u = xr.open_dataset(glob.glob(f"{run}/outputs/u/{m}/out-{s}-*-{m}-u.nc")[0]).u.sel(level=250).values[L - 1][band]
            v = xr.open_dataset(glob.glob(f"{run}/outputs/v/{m}/out-{s}-*-{m}-v.nc")[0]).v.sel(level=250).values[L - 1][band]
            e = 0.5 * (np.abs(np.fft.rfft(u, axis=1)) ** 2 + np.abs(np.fft.rfft(v, axis=1)) ** 2) / 360 ** 2
            acc_.append(np.average(e, axis=0, weights=np.cos(np.deg2rad(lat[band]))))
    ke[L] = np.mean(acc_, 0).tolist()

# ---- timing from the Autosubmit STAT files ----
def durations(pat):
    out_ = []
    for f in glob.glob(pat):
        t = open(f).read().split()
        if len(t) >= 3 and t[2] == "COMPLETED": out_.append(int(t[1]) - int(t[0]))
    return out_
src = json.load(open(f"{run}/archive.json"))["source"].split(":", 1)[1]; expid = attrs.get("aiuq_experiment", "")
sim = durations(f"{src}/LOG_{expid}/{expid}_*_SIM_STAT_*") or durations(f"{run}/LOG_{expid}/{expid}_*_SIM_STAT_*")
ics = durations(f"{src}/LOG_{expid}/{expid}_*_PREPARE_ICS_STAT_*") or durations(f"{run}/LOG_{expid}/{expid}_*_PREPARE_ICS_STAT_*")

rk = {str(L): (np.sum(v, 0) / np.sum(v)).tolist() for L, v in ranks.items() if v}
met = dict(expid=expid, run=os.path.basename(run.rstrip("/")), commit=attrs.get("aiuq_commit", "")[:7], source=attrs.get("source", ""),
           starts=complete, members=M, days=int(ND), lead_days=day.tolist(), regions=reg, first=first,
           ood_start=ood_start, ood_lead=mean(ood_lead).tolist(), spread_clim=mean(spr_clim).tolist(), ranks=rk,
           ke250={str(k): v for k, v in ke.items()}, clim_samples=int(clim[need[0]]["n"]),
           timing=dict(sim_s=float(np.median(sim)) if sim else None, sim_jobs=len(sim), ics_s=float(np.median(ics)) if ics else None))
json.dump(met, open(f"{out}/metrics.json", "w"))
np.savez_compressed(f"{out}/fields.npz", lat=lat, lon=lon,
                    rmse5=np.sqrt(mean(sq_err5)), ratio5=k_ * np.sqrt(mean(var5)) / np.sqrt(mean(sq_err5)),
                    bias2030=mean(bias2030), dep2030=mean(dep2030), zstart=mean(z_start),
                    ood_start=mean([((truth[s] < clim[doy(s)]["lo"]) | (truth[s] > clim[doy(s)]["hi"])) for s in complete]) * 100)
print("ok", {k: round(v["useful"], 2) for k, v in reg.items()}, met["timing"])
