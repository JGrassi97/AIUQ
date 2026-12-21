"""Scorecard metrics from an AIUQ experiment in an output store, verified against ERA5 daily means.

python extract.py <store>/<expid>_<time> out_dir  ->  out_dir/metrics.json, out_dir/fields.npz

Runs on a host that reads /data (felipe reads it read-only). Every scorecard variable the experiment wrote is used:
Z500, T850, WS850 (850 hPa wind speed from u and v), T2m, TP. The reference is the ERA5 store
/data/users/jgrassi/era5/daily/<var>/era5-<var>-YYYY-MM.nc (era5_download.py of AIUQ-climatologies: 1-degree grid,
daily means of the 00/06/12/18 UTC analyses, the AIUQ daily convention; tp is the daily total). It gives
  - the truth of each forecast day, when the store has that month (else the variable is not verified), and
  - the 1991-2020 climatology of each calendar day (+-7 days): mean, standard deviation, range, 90th percentile.
For Z500 the CDS daily statistics on /data/datasets/obs/ERA5 fill months missing from the store.
"""
import sys, json, glob, os, re, datetime as dt
import numpy as np, xarray as xr

STORE = os.environ.get("AIUQ_ERA5_STORE", "/data/users/jgrassi/era5/daily") + "/{v}/era5-{v}-{y}-{m:02d}.nc"
Z500_CDS = "/data/datasets/obs/ERA5/geopotential/day/ERA5_geopotential_500hPa_day_{y}.nc"
G = 9.80665; CLIM_YEARS = range(1991, 2021); HALF = 7
# scorecard variable -> output variable(s) and level, ERA5 store variable(s) and level, factor to the shown unit
VARS = {"Z500": dict(out=("z",), lev=500, unit="m", f=1 / G), "T850": dict(out=("t",), lev=850, unit="K", f=1.0),
        "WS850": dict(out=("u", "v"), lev=850, unit="m/s", f=1.0), "T2m": dict(out=("t2m",), lev=None, unit="K", f=1.0),
        "TP": dict(out=("tp",), lev=None, unit="mm/day", f=1000.0)}
REGIONS = {"global": (-90, 90, None), "NH extratropics": (20, 90, None), "tropics": (-20, 20, None),
           "SH extratropics": (-90, -20, None), "Europe": (35, 72, (-10, 40))}
RANK_DAYS = (3, 7, 14)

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
mean = lambda x: np.mean(np.array(x), 0)
doy = lambda t: dt.date.fromisoformat(str(t)[:10]).timetuple().tm_yday


# ---------------- the experiment ----------------
outs = sorted(os.path.basename(d) for d in glob.glob(f"{run}/outputs/*") if os.path.isdir(d))
files = sorted(glob.glob(f"{run}/outputs/z/*/out-*-z.nc")) or sorted(glob.glob(f"{run}/outputs/{outs[0]}/*/out-*.nc"))
starts = sorted({re.search(r"out-(\d{4}-\d{2}-\d{2})-", os.path.basename(f)).group(1) for f in files})
members = sorted({int(f.split("/")[-2]) for f in files}); M = len(members)
def ofile(v, s, m):
    f = glob.glob(f"{run}/outputs/{v}/{m}/out-{s}-*-{m}-{v}.nc"); return f[0] if f else None
complete = [s for s in starts if all(ofile(outs[0] if "z" not in outs else "z", s, m) for m in members)]
attrs = xr.open_dataset(files[0]).attrs
t_ = xr.open_dataset(files[0]).valid_time.values; OUT_H = int((t_[1] - t_[0]) / np.timedelta64(1, "h")) if len(t_) > 1 else 24
avail = [K for K, c in VARS.items() if all(v in outs for v in c["out"])]
print("starts", complete, "members", members, "variables", avail, flush=True)


def daily(d):
    """Daily means (the ERA5 definition) when the output is sub-daily; tp is summed. Daily outputs pass through."""
    if OUT_H >= 24: return d
    return d.resample(valid_time="1D").sum() if d.name == "tp" else d.resample(valid_time="1D").mean()


def model(K, s):
    """member, day, lat, lon in the shown unit; and the valid days."""
    c = VARS[K]; arr = []
    for m in members:
        fs = []
        for v in c["out"]:
            d = xr.open_dataset(ofile(v, s, m))[v]
            if c["lev"] is not None: d = d.sel(level=c["lev"])
            fs.append(daily(d))
        days = fs[0].valid_time.values
        a = np.hypot(fs[0].values, fs[1].values) if K == "WS850" else fs[0].values * c["f"]
        arr.append(a.astype(np.float32))
    return np.array(arr), days


_cache = {}
def store_month(K, y, mo):
    """ERA5 daily fields of one month in the shown unit, {date: field}, or None if the store lacks the month."""
    key = (K, y, mo)
    if key in _cache: return _cache[key]
    c = VARS[K]; fs = []
    for v in c["out"]:
        f = STORE.format(v=v, y=y, m=mo)
        if not os.path.exists(f): _cache[key] = None; return None
        d = xr.open_dataset(f)[v]
        if c["lev"] is not None: d = d.sel(level=c["lev"])
        fs.append(d.load())
    a = np.hypot(fs[0].values, fs[1].values) if K == "WS850" else fs[0].values * c["f"]
    r = {str(t)[:10]: x.astype(np.float32) for t, x in zip(fs[0].valid_time.values, a)}
    if len(_cache) > 64: _cache.clear()
    _cache[key] = r; return r


def z500_cds(y):
    if not os.path.exists(Z500_CDS.format(y=y)): return {}
    d = xr.open_dataset(Z500_CDS.format(y=y)).z.isel(pressure_level=0, latitude=slice(None, None, -4), longitude=slice(None, None, 4)) / G
    return {str(t)[:10]: a.astype(np.float32) for t, a in zip(d.valid_time.values, d.values)}


def truth_days(K, days):
    """ERA5 of the given days, or None when any is missing."""
    out_ = {}; extra = {}
    for t in days:
        y, mo = int(t[:4]), int(t[5:7]); r = store_month(K, y, mo)
        if r is None and K == "Z500":
            if y not in extra: extra[y] = z500_cds(y)
            r = extra[y]
        if not r or t not in r: return None
        out_[t] = r[t]
    return out_


def climatology(K, doys):
    """1991-2020 statistics of each calendar day, from the days within +-HALF of it."""
    want = {(d + o - 1) % 366 + 1 for d in doys for o in range(-HALF, HALF + 1)}
    months = sorted({(dt.date(2001, 1, 1) + dt.timedelta(days=min(d, 365) - 1)).month for d in want})
    stack = {}
    for y in CLIM_YEARS:
        for mo in months:
            r = store_month(K, y, mo)
            if r is None: continue
            for t, a in r.items():
                if doy(t) in want: stack.setdefault(doy(t), []).append(a)
    _cache.clear()
    if not stack: return None
    cl = {}
    for d in doys:
        s_ = np.stack([a for o in range(-HALF, HALF + 1) for a in stack.get((d + o - 1) % 366 + 1, [])])
        cl[d] = dict(mean=s_.mean(0), std=s_.std(0), lo=s_.min(0), hi=s_.max(0), p90=np.percentile(s_, 90, axis=0).astype(np.float32), n=len(s_))
    return cl


# ---------------- metrics of one variable ----------------
def useful(acc, ND):
    acc = np.asarray(acc); i = int(np.argmax(acc < 0.6))
    if acc[i] >= 0.6: return float(ND)
    return float(i + (acc[i - 1] - 0.6) / (acc[i - 1] - acc[i])) if i else 1.0      # day i is index i-1


V = {}; F = {}; six = {}; first = []; ND = None; on_era5 = attrs.get("aiuq_initial_conditions") == "era5"
for K in avail:
    data = {}
    for s in complete:
        data[s] = model(K, s)
        if K == "Z500" and OUT_H <= 6:
            raw = np.array([xr.open_dataset(ofile("z", s, m)).z.sel(level=500).isel(valid_time=slice(0, 5 * 24 // OUT_H + 1)).values / G for m in members])
            six[s] = (np.diff(am(raw), axis=1).mean(0) * (6 / OUT_H)).tolist()
    nd = min(z.shape[1] for z, _ in data.values()); ND = nd if ND is None else min(ND, nd)
    valid = {s: [str(t)[:10] for t in data[s][1][:nd]] for s in complete}
    truth = {s: truth_days(K, valid[s]) for s in complete}; vstarts = [s for s in complete if truth[s] is not None]; verified = bool(vstarts)
    start_truth = {s: (truth_days(K, [s]) or {}).get(s) for s in complete} if on_era5 else {}
    cl = climatology(K, sorted({doy(t) for s in complete for t in valid[s]} | {doy(s) for s in complete}))
    print(K, f"verified on {len(vstarts)} of {len(complete)} starts", "climatology" if cl else "no climatology", flush=True)
    r = {k: dict(acc=[], rmse=[], spread=[], drift=[]) for k in REGIONS}; o = dict(ood_lead=[], spread_clim=[], ood_start=[], rpos=[], oodmap=[], zstart=[])
    mp = dict(sq5=[], v5=[], sq37=[], v37=[], bias2030=[], dep2030=[]); rk = {L: [] for L in RANK_DAYS}; rel = []
    for s in complete:
        z = data[s][0][:, :nd]; em = z.mean(0); var = z.var(0, ddof=1) if M > 1 else np.zeros_like(em); tv = valid[s]
        if cl:
            cm = np.stack([cl[doy(t)]["mean"] for t in tv]); cs = np.stack([cl[doy(t)]["std"] for t in tv])
            lo = np.stack([cl[doy(t)]["lo"] for t in tv]); hi = np.stack([cl[doy(t)]["hi"] for t in tv])
            for k in REGIONS: r[k]["drift"].append(am(em - cm, k))
            o["ood_lead"].append(am(((z < lo) | (z > hi)).astype(np.float32)).mean(0) * 100); o["spread_clim"].append(np.sqrt(am(var)) / np.sqrt(am(cs ** 2)))
            sl = slice(19, min(30, nd)); mp["dep2030"].append((em[sl] - cm[sl]).mean(0))
            t0 = start_truth.get(s)
            if t0 is not None:
                c0 = cl[doy(s)]; out0 = (t0 < c0["lo"]) | (t0 > c0["hi"])
                o["ood_start"].append(float(am(out0.astype(float)) * 100)); o["oodmap"].append(out0); o["zstart"].append((t0 - c0["mean"]) / np.maximum(c0["std"], 1e-6))
                o["rpos"].append(((t0 - (c0["lo"] + c0["hi"]) / 2) / np.maximum((c0["hi"] - c0["lo"]) / 2, 1e-6)).astype(np.float16))
        if truth[s] is not None:
            tru = np.stack([truth[s][t] for t in tv])
            for k in REGIONS:
                w = W * MASKS[k]; r[k]["rmse"].append(np.sqrt(am((em - tru) ** 2, k))); r[k]["spread"].append(np.sqrt(am(var, k)))
                if cl:
                    fa, ta = em - cm, tru - cm
                    r[k]["acc"].append([np.sum(w * fa[i] * ta[i]) / np.sqrt(np.sum(w * fa[i] ** 2) * np.sum(w * ta[i] ** 2)) for i in range(nd)])
            if K == "Z500": first.append(dict(start=s, members=[am(z[j] - tru).tolist() for j in range(M)], mean=am(em - tru).tolist()))
            mp["sq5"].append((em[4] - tru[4]) ** 2); mp["v5"].append(var[4]); mp["sq37"].append(((em[2:7] - tru[2:7]) ** 2).mean(0)); mp["v37"].append(var[2:7].mean(0))
            sl = slice(19, min(30, nd)); mp["bias2030"].append((em[sl] - tru[sl]).mean(0))
            for L in RANK_DAYS:
                if L <= nd and M > 1: rk[L].append(np.bincount((z[:, L - 1] < tru[L - 1][None]).sum(0).ravel(), weights=W.ravel(), minlength=M + 1))
            if K == "T2m" and cl and nd >= 7 and M > 1:                                   # reliability of T2m above its 90th percentile, day 7
                p90 = cl[doy(tv[6])]["p90"]; rel.append(((z[:, 6] > p90).mean(0), (tru[6] > p90)))
    kq = np.sqrt((M + 1) / M) if M > 1 else 1.0; reg = {}
    for k in REGIONS:
        e = dict()
        if verified:
            rmse = np.sqrt(mean(np.square(r[k]["rmse"]))); spread = np.sqrt(mean(np.square(r[k]["spread"])))
            e.update(rmse=rmse.tolist(), spread=spread.tolist(), ratio=(kq * spread / rmse).tolist(), bias=None)
            if r[k]["acc"]: acc = mean(r[k]["acc"]); e.update(acc=acc.tolist(), useful=useful(acc, nd))
        if r[k]["drift"]: e.update(drift=mean(r[k]["drift"]).tolist(), drift_lo=np.min(r[k]["drift"], 0).tolist(), drift_hi=np.max(r[k]["drift"], 0).tolist())
        reg[k] = e
    v = dict(unit=VARS[K]["unit"], verified=verified, verified_starts=vstarts, climatology=bool(cl), days=nd, regions=reg)
    if o["ood_lead"]: v.update(ood_lead=mean(o["ood_lead"]).tolist(), spread_clim=mean(o["spread_clim"]).tolist())
    if o["ood_start"]: v.update(ood_start=o["ood_start"])
    if any(rk.values()): v["ranks"] = {str(L): (np.sum(h, 0) / np.sum(h)).tolist() for L, h in rk.items() if h}
    if rel:
        p = np.concatenate([a.ravel() for a, _ in rel]); ob = np.concatenate([b.ravel() for _, b in rel]); w = np.tile(W.ravel(), len(rel))
        bins = np.round(p * M).astype(int); v["reliability"] = [[k / M, float(np.sum(w[bins == k] * ob[bins == k]) / np.sum(w[bins == k])), float(np.sum(w[bins == k]) / np.sum(w))]
                                                                for k in range(M + 1) if np.sum(w[bins == k]) > 0]
    V[K] = v
    if mp["sq5"]: F[f"{K}_rmse5"] = np.sqrt(mean(mp["sq5"])); F[f"{K}_ratio37"] = kq * np.sqrt(mean(mp["v37"])) / np.sqrt(mean(mp["sq37"])); F[f"{K}_bias2030"] = mean(mp["bias2030"])
    if mp["dep2030"]: F[f"{K}_dep2030"] = mean(mp["dep2030"])
    if o["oodmap"]: F[f"{K}_oodmap"] = mean(o["oodmap"]) * 100; F[f"{K}_rpos"] = np.array(o["rpos"]); F[f"{K}_zstart"] = mean(o["zstart"])
    del data, truth

maps = [F[f"{K}_oodmap"] for K in avail if f"{K}_oodmap" in F]
if maps: F["ood_all"] = mean(maps)                                     # share of variables x start dates outside the ERA5 range


# ---------------- timing from the Autosubmit STAT files ----------------
def durations(pat):
    out_ = []
    for f in glob.glob(pat):
        t = open(f).read().split()
        if len(t) >= 3 and t[2] == "COMPLETED": out_.append(int(t[1]) - int(t[0]))
    return out_
expid = attrs.get("aiuq_experiment", ""); src = json.load(open(f"{run}/archive.json")).get("source", ":").split(":", 1)[1]
sim = durations(f"{src}/LOG_{expid}/{expid}_*_SIM_STAT_*") or durations(f"{run}/LOG_{expid}/{expid}_*_SIM_STAT_*")
ics = durations(f"{src}/LOG_{expid}/{expid}_*_PREPARE_ICS_STAT_*") or durations(f"{run}/LOG_{expid}/{expid}_*_PREPARE_ICS_STAT_*")

met = dict(model=attrs.get("aiuq_model", ""), checkpoint=attrs.get("aiuq_checkpoint", ""), ics=attrs.get("aiuq_initial_conditions", ""),
           run_type=attrs.get("aiuq_run_type", ""), standard=attrs.get("aiuq_standard", ""), outputs=outs, out_hours=OUT_H,
           six_hourly=six or None, expid=expid, run=os.path.basename(run.rstrip("/")), commit=attrs.get("aiuq_commit", "")[:7],
           starts=complete, members=M, days=int(ND), lead_days=list(range(1, ND + 1)), vars=V, first=first,
           timing=dict(sim_s=float(np.median(sim)) if sim else None, sim_jobs=len(sim), ics_s=float(np.median(ics)) if ics else None))
json.dump(met, open(f"{out}/metrics.json", "w"))
np.savez_compressed(f"{out}/fields.npz", lat=lat, lon=lon, **F)
print("ok", {K: (round(v["regions"]["global"].get("useful", -1), 1), v["verified"]) for K, v in V.items()}, met["timing"])
