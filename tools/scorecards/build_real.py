"""Scorecard from real data, in the layout of the prototype (build.py): same pages, same figures in the same places.

python build_real.py <extract_dir> [out_stem]  ->  scorecard_<stem>.html (A4); scorecard.py prints it to PDF.

<extract_dir> holds metrics.json and fields.npz written by extract.py. Model, checkpoint and initial conditions are
read from the metrics (they come from the AIUQ output attributes); names, grid and credits from credits.yml,
docs/support-matrix.yml and conf/cards. A figure whose data does not exist is drawn as a grey "Not applicable" area
with the reason, so every scorecard has the same structure.
"""
import json, sys, pathlib, html, re
import numpy as np, yaml
from figures import rank_regions
import plot as P
from plot import Chart, INK, MUT, LINE, MIST, CORAL, CORAL_D, AZURE, ACTION, REF, tx
from old import credits_table
from build import FAMILY, SCALE, HW, FW, FONTS, lockup, sec, fg

HERE = pathlib.Path(__file__).parent; ROOT = HERE.parents[1]; E = html.escape
NA_CSS = (".ro>div.na{background:repeating-linear-gradient(45deg,#f5f8fc 0 5px,#e9eef5 5px 10px)}"
          ".ro>div.na .v{color:#9aa6b8}")
HATCH = f'<defs><pattern id="hx" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0,0V6" stroke="{LINE}" stroke-width="2.4"/></pattern></defs>'
REG = {"NH extratropics": CORAL_D, "global": INK, "tropics": ACTION}
# scorecard variable -> what the model must write (AIUQ-st short names) and how it is named on the page
VAR = {"Z500": (("z",), "500 hPa height"), "T850": (("t",), "850 hPa temperature"), "WS850": (("u", "v"), "850 hPa wind"),
       "T2m": (("t2m",), "2 m temperature"), "TP": (("tp",), "precipitation"), "Q850": (("q",), "850 hPa humidity")}
NO_ERA5 = {"Q850": "850 hPa humidity", "SST": "sea surface temperature", "ci": "sea ice", "ke250": "250 hPa wind"}   # not in the ERA5 store yet
BS = {"K": 2, "m": 30, "m/s": 2, "mm/day": 2}          # half-width of the departure bars (fixed scales)


# ---------------- what this run can show ----------------
class Facts:
    """What the page needs to know about the run, and why a measure is missing when it is."""

    def __init__(self, m, credits):
        self.m = m; self.ckpt = m["checkpoint"]; key = credits["checkpoints"].get(self.ckpt)
        if key is None: sys.exit(f"credits.yml: no entry for checkpoint {self.ckpt}")
        if m["ics"] not in credits["ics"]: sys.exit(f"credits.yml: no entry for initial conditions {m['ics']}")
        self.md = credits["models"][key]; self.ic = credits["ics"][m["ics"]]
        sm = yaml.safe_load(open(ROOT / "docs/support-matrix.yml"))
        cp = next((c for mm in sm["models"] for c in mm["checkpoints"] if c["label"] == self.ckpt), {})
        self.title = cp.get("title", self.md["name"]); self.grid = cp.get("grid", self.md.get("grid", ""))
        card = ROOT / f"conf/cards/models/{m['model']}_card.yml"; mc = yaml.safe_load(open(card)) if card.exists() else {}
        self.produces = set((mc.get("checkpoints", {}).get(self.ckpt) or {}).get("outputs", []))
        self.n_fields = len(mc.get("variables", {})) or None
        self.family = next((f for f in P.MODEL if f in m["model"]), "aifs"); self.name = FAMILY.get(self.family, self.md["name"])
        self.verifiable = bool(self.ic.get("verifiable")); self.ensemble = m["members"] > 1
        self.sub6 = (m.get("out_hours") or 24) <= 6; self.V = m["vars"]

    def why(self, *need):
        """Reason a measure is not shown, or None. need: flags (truth, 6h, ens, start, land) and per variable
        'K' (written), 'truth:K' (verified against ERA5), 'clim:K' (ERA5 climatology), 'start:K' (start against the range)."""
        for n_ in need:
            kind, _, K = n_.partition(":") if ":" in n_ else ("", "", n_)
            if n_ == "truth":
                if not self.verifiable: return f"{self.ic['short']} is a simulated state: no real weather to compare with"
            elif n_ == "6h":
                if not self.sub6: return f"{hours(self.m)} output: the first 6 hours are not resolved"
            elif n_ == "ens":
                if not self.ensemble: return "a single member: no ensemble spread"
            elif n_ == "start":
                if self.m["ics"] != "era5": return "the starting state is not kept after the run"
            elif n_ == "land": return f"{self.name} has no land-surface state" if "swvl1" not in self.produces else "no ERA5 reference for soil moisture yet"
            else:
                if K in NO_ERA5 and kind: return f"no ERA5 reference for {NO_ERA5[K]} yet"
                if K in VAR and K not in self.V:
                    outs, long = VAR[K]
                    if not all(o in self.produces for o in outs): return f"{self.name} does not produce {long}"
                    return f"{long} was not written by this run"
                v = self.V.get(K, {})
                if kind == "truth":
                    r = self.why("truth")
                    if r: return r
                    if not v.get("verified"): return f"no ERA5 yet for the dates of these forecasts"
                if kind == "clim" and not v.get("climatology"): return "no ERA5 1991–2020 climatology for it"
                if kind == "start":
                    r = self.why("start")
                    if r: return r
                    if not v.get("ood_start"): return "no ERA5 for the start dates"
        return None


def hours(m):
    h = m.get("out_hours") or 24; return "daily-mean" if h == 24 else f"{h}-hourly"


# ---------------- grey areas and helpers ----------------
def na(W, H, title, why):
    w = min(W - 24, max(150, 5.0 * len(why) + 34)); cx = W / 2; cy = (H + 18) / 2
    return (f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="Not applicable: {E(why)}">{HATCH}' + tx(0, 9, title, "l")
            + f'<rect x="0" y="18" width="{W}" height="{H - 22}" rx="14" fill="url(#hx)"/>'
            f'<rect x="{cx - w / 2:.1f}" y="{cy - 18:.1f}" width="{w:.1f}" height="36" rx="18" fill="#fff" stroke="{LINE}"/>'
            + tx(cx, cy - 2, "Not applicable", "b", "middle") + tx(cx, cy + 11, why, "t", "middle") + "</svg>")


_MAPH = {}
def na_map(W, title, why):
    if W not in _MAPH: _MAPH[W] = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', P.cmap(np.zeros((181, 361)), W, [1, 2, 3, 4, 5], "x")).group(1))
    return na(W, _MAPH[W], title, why)


def grid(f):
    """extract.py fields are on lon 0..359; the map code wants lon -180..180 (361 columns)."""
    f = np.roll(np.asarray(f, float), 180, axis=-1); return np.concatenate([f, f[..., :1]], axis=-1)


def smooth(f):
    """3 x 3 box mean on the 1-degree grid (wraps in longitude): a ratio of two noisy fields is noisier still."""
    from scipy.ndimage import uniform_filter
    return uniform_filter(np.asarray(f, float), size=3, mode=("nearest", "wrap"))


def EM(X): return "ensemble mean" if X.ensemble else "forecast"


def n(x, d=1): return f"{x:.{d}f}"
def join(xs): return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
def gl(X, K, key): return X.V[K]["regions"]["global"][key]


# ---------------- figures ----------------
def charts(m, F, X):
    MC = P.MODEL[X.family]; D = m["days"]; day = np.array(m["lead_days"]); g = {}; d = {}
    T2 = dict(edges=[0.5, 1, 1.5, 2, 3], ends=("colder", "warmer"), unit="K")

    # page 1: hero
    if X.verifiable:
        w = X.why("truth:T2m")
        if w: g["hero"] = na_map(640, "2 m temperature, forecast days 20–30, minus ERA5 (K)", w)
        else:
            bt = grid(F["T2m_bias2030"]); r = rank_regions(bt); d["bias_regions"] = [(x[0], x[1]) for x in r]
            g["hero"] = P.cmap(bt, 640, title="2 m temperature, forecast days 20–30, minus ERA5 (K)", regions=r, **T2)
    else:
        w = X.why("start") or ("" if "ood_all" in F else "no ERA5 for the start dates")
        g["hero"] = (na_map(640, "Share of variables outside the ERA5 1991–2020 range at the start (%)", w) if w else
                     P.cmap(grid(F["ood_all"]), 640, [1, 2, 4, 6, 8, 10, 12, 16], "Share of variables outside the ERA5 1991–2020 range at the start (%)", kind="seq", unit="%", fmt="{:.0f}"))

    # page 2: the start
    w = X.why("start") or ("" if "ood_all" in F else "no ERA5 for the start dates")
    if w: g["ood"] = na_map(HW, "Outside the ERA5 1991–2020 range (%)", w)
    else:
        oo = grid(F["ood_all"]); r = rank_regions(oo, 2); d["ood_regions"] = [x[0] for x in r]
        nv = sum(1 for K in X.V if f"{K}_oodmap" in F)
        g["ood"] = P.cmap(oo, HW, [1, 2, 4, 6, 8, 10, 12, 16], f"Outside the ERA5 1991–2020 range: share of {nv} variables × start dates (%)", kind="seq", regions=r, unit="%", fmt="{:.0f}")
    g["strips"] = strips(m, F, X, MC)
    g["soil"] = na_map(HW, "Top soil moisture against ERA5 (standard deviations)", X.why("land"))
    g["shock"] = na_map(HW, "T850 change in the first 6 h minus ERA5's (K)", X.why("6h") or "no 6-hourly ERA5 reference on hand yet")

    # first days
    w6 = X.why("6h")
    if w6: g["shock_ts"] = na(FW, 220, "Z500 change of the global mean, m per 6 h", w6)
    else:
        sx = np.mean(list(m["six_hourly"].values()), 0); t = np.arange(1, len(sx) + 1) * 6 / 24; d["shock_m"] = float(sx[0])
        lo, hi = min(-7.5, np.floor(sx.min() / 2.5) * 2.5), max(7.5, np.ceil(sx.max() / 2.5) * 2.5)
        c = Chart(FW, 220, (0, 5), (lo, hi), m=(32, 120, 18, 30)).rect(0, 5, -5, 5, MIST).axes(range(6), np.arange(lo, hi + 0.1, 2.5), "forecast day", "Z500 change of the global mean, m per 6 h")
        c.txt(0, -5, "±5 m: ERA5's usual 6-hour change", MUT, "t", "start", 6, -5).line(t, sx, INK, 2.5, end="ensemble mean")
        g["shock_ts"] = c.dot(t[0], sx[0], CORAL_D).txt(t[0], sx[0], f"{sx[0]:+.1f} m in the first 6 h", CORAL_D, "b", "start", 8, 4).svg("6-hourly change of global-mean Z500")

    # page 3: the forecast
    wz = X.why("truth:Z500", "clim:Z500")
    if wz: g["acc"] = na(HW, 168, "Anomaly correlation, Z500", wz)
    else:
        sel = day <= 15; u = gl(X, "Z500", "useful"); c = Chart(HW, 168, (0, 15), (0, 1)).axes(range(0, 16, 3), [0, 0.2, 0.4, 0.6, 0.8, 1], "forecast day", "Anomaly correlation, Z500").hline(0.6, MUT, 1, "0.6 useful")
        c.line(day[sel], np.array(gl(X, "Z500", "acc"))[sel], MC, 2, end=X.name).dot(u, 0.6, CORAL_D)
        g["acc"] = c.txt(u, 0.6, f"day {u:.1f}", CORAL_D, "b", "end", -7, 16).svg("Anomaly correlation against ERA5")
    we = X.why("truth:Z500", "ens")
    if we: g["spread_error"] = na(HW, 168, "Z500, m", we)
    else:
        sel = day <= 15; e = np.array(gl(X, "Z500", "rmse"))[sel]; sp = (np.array(gl(X, "Z500", "spread")) * np.sqrt((m["members"] + 1) / m["members"]))[sel]
        top = max(80, np.ceil(max(e.max(), sp.max()) / 20) * 20)
        c = Chart(HW, 168, (0, 15), (0, top)).axes(range(0, 16, 3), range(0, int(top) + 1, 20), "forecast day", "Z500, m").band(day[sel], np.minimum(sp, e), e, CORAL, 0.3)
        g["spread_error"] = c.line(day[sel], e, INK, 2.5, end="error").line(day[sel], sp, MC, 2, end="spread").svg("Spread and error")
    w = X.why("truth:Z500")
    g["rmse"] = (na_map(HW, f"Z500 error of the {EM(X)} at day 5 (m)", w) if w else
                 P.cmap(grid(F["Z500_rmse5"]), HW, [10, 20, 30, 40, 50, 60, 80, 100], f"Z500 error of the {EM(X)} at day 5 (m)", kind="seq",
                        regions=rank_regions(grid(F["Z500_rmse5"]), 2), unit="m", fmt="{:.0f}"))
    if we: g["ratio"] = na_map(HW, "Spread / error of Z500 (1 = calibrated)", we)
    else:
        ra = grid(smooth(F["Z500_ratio37"])); d["ratio_regions"] = [x[0] for x in rank_regions(1 - ra, 2, absval=False)]
        g["ratio"] = P.cmap(ra, HW, [0.05, 0.1, 0.2, 0.3, 0.4], "Spread / error of Z500, days 3–7 (1 = calibrated)", center=1.0, ends=("narrow", "wide"), lfmt="{:.2f}")
    w = X.why("truth:T850", "ens")
    g["rank"] = na(HW, 168, "Rank of ERA5 among the members, T850", w) if w else ranks(m, X, MC, "T850")
    w = X.why("truth:T2m", "clim:T2m", "ens") or ("" if X.V.get("T2m", {}).get("reliability") else "too few forecasts")
    g["reliability"] = na(HW, 168, "T2m above its 90th percentile, day 7", w) if w else reliability(X, MC)
    g["spectra"] = na(FW, 170, "Kinetic energy at 250 hPa, relative to ERA5", X.why("truth:ke250"))

    # page 4: the climate
    w = X.why("clim:T2m")
    if w: g["drift"] = na(FW, 230, "2 m temperature minus ERA5 climatology, K", w)
    else:
        R = X.V["T2m"]["regions"]; ends = [R[k]["drift"][-1] for k in REG]; lo, hi = min(-0.2, np.floor(min(min(R[k]["drift_lo"]) for k in REG) * 5) / 5), max(0.6, np.ceil(max(max(R[k]["drift_hi"]) for k in REG) * 5) / 5)
        c = Chart(FW, 230, (0, D), (lo, hi), m=(32, 150, 18, 30)).axes(range(0, D + 1, 5), np.arange(lo, hi + 0.01, 0.2), "forecast day", "2 m temperature minus ERA5 climatology, K", yf="{:+.1f}").hline(0, MUT, 0.8)
        for k, col in REG.items(): c.band(day, R[k]["drift_lo"], R[k]["drift_hi"], col).line(day, R[k]["drift"], col, 2.5 if k == "global" else 2, end=f"{R[k]['drift'][-1]:+.2f} K  {k}")
        g["drift"] = c.svg("Drift of 2 m temperature")
    w = X.why("clim:T2m"); g["bias_t2m"] = na_map(HW, "2 m temperature, days 20–30, minus ERA5 climatology (K)", w) if w else P.cmap(grid(F["T2m_dep2030"]), HW, title="2 m temperature, days 20–30, minus ERA5 climatology (K)", **T2)
    w = X.why("clim:TP"); g["bias_tp"] = (na_map(HW, "Precipitation, days 20–30, minus ERA5 climatology (mm/day)", w) if w else
                                         P.cmap(grid(F["TP_dep2030"]), HW, [0.5, 1, 1.5, 2, 2.5], "Precipitation, days 20–30, minus ERA5 climatology (mm/day)", flip=True, ends=("drier", "wetter")))
    g["plume"] = plume(m, MC); g["byvar"] = byvar(m, X, MC)
    return g, d


def ranks(m, X, MC, K):
    nm = m["members"]; hs = sorted(X.V[K]["ranks"].items(), key=lambda x: int(x[0])); top = max(0.15, max(max(h) for _, h in hs) * 1.05)
    o = [f'<svg viewBox="0 0 {HW} 168" class="fx" role="img" aria-label="Rank histograms">', tx(0, 9, f"Rank of ERA5 among the members, {K}", "l")]
    for j, (L, h) in enumerate(hs):
        x0 = j * 118; bw = 106 / (nm + 1); Y = lambda v: 140 - v / top * 100; ex = 1 / (nm + 1)
        for i, v in enumerate(h): o.append(f'<rect x="{x0 + i * bw:.1f}" y="{Y(v):.1f}" width="{bw * 0.77:.1f}" height="{140 - Y(v):.1f}" rx="2" fill="{MC}"/>')
        o.append(f'<path d="M{x0},{Y(ex):.1f}h106" stroke="{INK}" stroke-width="1"/><path d="M{x0},140h106" stroke="{MUT}" stroke-width=".8"/>' + tx(x0, 28, f"day {L}", "b") + tx(x0, 153, "lowest", "t") + tx(x0 + 106, 153, "highest", "t", "end"))
    o.append(tx(HW, 167, "ink line: a flat histogram, as from a calibrated ensemble", "t", "end")); return "".join(o) + "</svg>"


def reliability(X, MC):
    r = np.array(X.V["T2m"]["reliability"]); c = Chart(HW, 168, (0, 1), (0, 1), m=(110, 93, 18, 30)).axes([0, 0.5, 1], [0, 0.5, 1], "forecast probability", "T2m above its 90th percentile, day 7: observed frequency")
    c.line([0, 1], [0, 1], REF, 1.5, end="perfect").line(r[:, 0], r[:, 1], MC, 2, end=X.name)
    for a, b, _ in r: c.dot(a, b, MC, 2.4)
    return c.svg("Reliability diagram")


def plume(m, col, W=330, H=124):
    """Members of one start, as in the prototype: global-mean Z500 minus ERA5 of every member, ensemble mean in ink."""
    D = m["days"]
    if not m.get("first"): return na(W, H, "", "no ERA5 for these dates")
    fs = m["first"][0]; ys = np.array(fs["members"]); mn = np.array(fs["mean"]); t = np.array(m["lead_days"][:len(mn)])
    lim = max(4.0, np.abs(ys).max()); x = 10 + t / D * (W - 30); Y = lambda v: 52 - v / lim * 34
    o = [f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="{len(ys)} ensemble members over {D} days">']
    u = m["vars"]["Z500"]["regions"]["global"].get("useful")
    if u and u < D: xu = 10 + u / D * (W - 30); o.append(f'<path d="M{xu:.1f},14V{H - 22}" stroke="{LINE}" stroke-width="1"/>' + tx(xu + 5, 12, f"useful to day {u:.1f}", "t"))
    for y in ys:
        o.append('<path d="M' + "L".join(f"{p:.1f},{Y(q):.1f}" for p, q in zip(x, y)) + f'" fill="none" stroke="{col}" stroke-width="1" opacity=".65"/>'
                 f'<circle cx="{x[-1]:.1f}" cy="{Y(y[-1]):.1f}" r="1.6" fill="{col}"/>')
    o.append('<path d="M' + "L".join(f"{p:.1f},{Y(q):.1f}" for p, q in zip(x, mn)) + f'" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>')
    o.append(f'<circle cx="{x[0]:.1f}" cy="{Y(mn[0]):.1f}" r="4" fill="{INK}"/>')
    yb = H - 18; o.append(f'<path d="M{x[0]:.1f},{yb}H{x[-1]:.1f}" stroke="{MUT}" stroke-width=".8"/>')
    for dd in [1] + list(range(10, D + 1, 10)):
        xx = 10 + dd / D * (W - 30); o.append(f'<path d="M{xx:.1f},{yb}v4" stroke="{MUT}" stroke-width=".8"/>' + tx(xx, yb + 14, f"day {dd}", "t", "middle"))
    return "".join(o) + "</svg>"


def strips(m, F, X, MC):
    """Start values placed in the ERA5 1991-2020 range of that day, by variable, as in the prototype."""
    rows = [("T850", "start:T850"), ("Z500", "start:Z500"), ("Q850", "start:Q850"), ("SST", "start:SST"), ("Soil moisture", "land"), ("Snow depth", "land"), ("Sea ice", "start:ci")]
    W, H = HW, 214; Xp = lambda q: 92 + (q + 2.6) / 5.2 * (W - 132); rng = np.random.default_rng(0); lat = np.arange(-90, 90.1, 1.0)
    o = [f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="Start values against the ERA5 range">{HATCH}']
    for i, (v, need) in enumerate(rows):
        y = 12 + i * 25; why = X.why(need); o.append(tx(84, y + 3.5, v, "b", "end"))
        if why or f"{v}_rpos" not in F:
            o.append(f'<rect x="{Xp(-2.6):.1f}" y="{y - 10}" width="{Xp(2.6) - Xp(-2.6):.1f}" height="20" rx="10" fill="url(#hx)"/>' + tx(W, y + 3.5, "n/a", "t", "end", MUT)); continue
        rp = np.asarray(F[f"{v}_rpos"], float); wgt = np.broadcast_to(np.cos(np.deg2rad(lat))[None, :, None], rp.shape).ravel()
        idx = rng.choice(rp.size, 320, p=wgt / wgt.sum()); xs = np.clip(rp.ravel()[idx], -2.5, 2.5); ys = y + rng.uniform(-7, 7, 320); ins = np.abs(xs) <= 1
        o.append(f'<rect x="{Xp(-1):.1f}" y="{y - 10}" width="{Xp(1) - Xp(-1):.1f}" height="20" rx="10" fill="{MIST}" stroke="{LINE}" stroke-width=".8"/>')
        for sl, c, sw, op in ((ins, MC, 1.6, .45), (~ins, CORAL, 2.6, 1)):
            o.append('<path d="' + "".join(f"M{Xp(a):.1f},{b:.1f}h.01" for a, b in zip(xs[sl], ys[sl])) + f'" stroke="{c}" stroke-width="{sw}" stroke-linecap="round" opacity="{op}"/>')
        p = float(np.mean(X.V[v]["ood_start"])); o.append(tx(W, y + 3.5, f"{p:.0f} %", "b" if p >= 5 else "t", "end", CORAL_D if p >= 5 else MUT))
    yb = H - 22; o.append(f'<path d="M{Xp(-2.6):.1f},{yb}H{Xp(2.6):.1f}" stroke="{MUT}" stroke-width=".8"/>')
    for q, lab in ((-1, "ERA5 min"), (0, "mid-range"), (1, "ERA5 max")): o.append(f'<path d="M{Xp(q):.1f},{yb}v4" stroke="{MUT}" stroke-width=".8"/>' + tx(Xp(q), yb + 14, lab, "t", "middle"))
    return "".join(o) + "</svg>"


def byvar(m, X, MC):
    """Page-1 graphic by variable, as in the prototype; cells without data are grey."""
    D = m["days"]; W, H = FW, 176
    rows = [("T2m", "2 m temperature"), ("T850", "850 hPa temperature"), ("Z500", "500 hPa height"), ("WS850", "850 hPa wind"), ("TP", "Precipitation")]
    cols = [(150, 262, "Start outside ERA5's range", "0", "10 %"), (300, 424, "Useful range", "0", "12 days"), (462, 566, "Spread / error, day 5", "0.4", "1.6"), (604, 706, f"Departure at day {D}", "−", "+")]
    o = [f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="Results by variable">{HATCH}']
    for x0, x1, t, a, b in cols: o.append(tx(x0, 10, t, "l") + tx(x0, H - 2, a, "t") + tx(x1, H - 2, b, "t", "end") + f'<path d="M{x0},{H - 14}H{x1}" stroke="{MUT}" stroke-width=".8"/>')
    pill = lambda x, y, w, c: f'<rect x="{x:.1f}" y="{y - 5}" width="{max(w, 0):.1f}" height="10" rx="5" fill="{c}"/>'
    grey = lambda x0, x1, y, gap=34: f'<rect x="{x0}" y="{y - 7}" width="{x1 - x0 - gap}" height="14" rx="7" fill="url(#hx)"/>' + tx(x1, y + 3.5, "n/a", "t", "end", MUT)
    for i, (K, lab) in enumerate(rows):
        y = 34 + i * 25; o.append(tx(0, y + 4, lab[0].upper() + lab[1:], "b") + f'<path d="M0,{y + 13}H{W}" stroke="{LINE}" stroke-width=".8"/>')
        whole = X.why(K)
        if whole:                                   # not produced or not written: one grey band across the row
            o.append(f'<rect x="150" y="{y - 7}" width="556" height="14" rx="7" fill="url(#hx)"/><rect x="{428 - 2.5 * len(whole) - 52:.1f}" y="{y - 7}" width="{5.0 * len(whole) + 104:.1f}" height="14" rx="7" fill="#fff"/>'
                     + tx(428, y + 3.5, f"not applicable · {whole}", "t", "middle", MUT)); continue
        v = X.V[K]; G = v["regions"]["global"]; u = v["unit"]
        x0, x1 = cols[0][:2]
        if not X.why(f"start:{K}"):
            p = float(np.mean(v["ood_start"])); full = x1 - x0 - 34
            o.append(pill(x0, y, full, MIST) + pill(x0, y, max(10, 10 + min(p, 10) / 10 * (full - 10)), CORAL) + tx(x1, y + 3.5, f"{p:.1f}", "t", "end", INK))
        else: o.append(grey(x0, x1, y))
        x0, x1 = cols[1][:2]
        if not X.why(f"truth:{K}", f"clim:{K}") and "useful" in G:
            full = x1 - x0 - 34; o.append(pill(x0, y, full, MIST) + pill(x0, y, min(G["useful"], 12) / 12 * full, MC) + tx(x1, y + 3.5, f"{G['useful']:.1f}", "t", "end", INK))
        else: o.append(grey(x0, x1, y))
        x0, x1 = cols[2][:2]
        if not X.why(f"truth:{K}", "ens"):
            r = G["ratio"][4]; Xq = lambda q: x0 + 5 + (q - 0.4) / 1.2 * (x1 - x0 - 44)
            o.append(pill(x0, y, x1 - x0 - 34, MIST) + f'<path d="M{Xq(1):.1f},{y - 7}v14" stroke="{INK}" stroke-width="2" stroke-linecap="round"/>'
                     f'<circle cx="{Xq(min(max(r, 0.4), 1.6)):.1f}" cy="{y}" r="5" fill="{CORAL}" stroke="#fff" stroke-width="1.8"/>' + tx(x1, y + 3.5, f"{r:.2f}", "t", "end", INK))
        else: o.append(grey(x0, x1, y))
        x0, x1 = cols[3][:2]
        if not X.why(f"clim:{K}"):
            dv = G["drift"][-1]; half = (x1 - x0 - 58) / 2; xc = x0 + half; w = max(-1, min(1, dv / BS[u])) * half
            o.append(pill(x0, y, 2 * half, MIST) + f'<rect x="{min(xc, xc + w):.1f}" y="{y - 5}" width="{abs(w):.1f}" height="10" fill="{CORAL if dv > 0 else AZURE}"/>'
                     f'<path d="M{xc},{y - 8}v16" stroke="{INK}" stroke-width="1"/>' + tx(x1, y + 3.5, f"{dv:+.2g} {u}", "t", "end", INK))
        else: o.append(grey(x0, x1, y, 58))
    return "".join(o) + "</svg>"


# ---------------- text ----------------
def texts(m, X, d):
    D = m["days"]; V = X.V; T = {}; ok = lambda *k: not X.why(*k)
    oo = [f"{n(np.mean(V[K]['ood_start']))} % for {VAR[K][1]}" for K in ("T850", "Z500", "WS850", "T2m", "TP") if K in V and ok(f"start:{K}")]
    T["ood"] = ((f"Outside the range ERA5 had on that day of the year in 1991–2020 the start has {join(oo)}"
                 + (f", most of it over {join(d['ood_regions'])}" if d.get("ood_regions") else "") + ".") if oo else f"The starting state is not measured: {X.why('start') or 'no ERA5 for the start dates'}.")
    T["shock"] = (f"Global-mean Z500 moves {d['shock_m']:+.1f} m in the first 6 hours." if "shock_m" in d else f"The change in the first hours is not measured: {X.why('6h')}.")
    us = [f"{n(gl(X, K, 'useful'))} days for {VAR[K][1]}" for K in ("Z500", "T850", "WS850", "T2m", "TP") if K in V and ok(f"truth:{K}", f"clim:{K}") and "useful" in V[K]["regions"]["global"]]
    T["skill"] = ((f"Against ERA5 the {EM(X)} keeps an anomaly correlation above 0.6 for {join(us)}."
                   + (f" 2 m temperature and precipitation are not applicable: {X.name} does not produce them." if X.why("T2m") and X.why("TP") else ""))
                  if us else f"Useful range and ensemble calibration are not measured: {X.why('truth') or X.why('truth:Z500')}.")
    T["calib"] = ((f"At day 5 the spread is {n(gl(X, 'Z500', 'ratio')[4], 2)} times the error of the ensemble mean for Z500 (1 is a calibrated ensemble)"
                   + (f"; over days 3–7 it is lowest over {join(d['ratio_regions'])}." if d.get("ratio_regions") else ".")) if ok("truth:Z500", "ens") else "Spread / error of Z500.")
    if ok("clim:T2m"):
        R = V["T2m"]["regions"]; T["climate"] = (f"By day {D} the global-mean 2 m temperature is {R['global']['drift'][-1]:+.2f} K from the ERA5 climatology of the same days "
                                                f"({R['NH extratropics']['drift'][-1]:+.2f} K in the northern extratropics, {R['tropics']['drift'][-1]:+.2f} K in the tropics).")
    else:
        dr = [f"{gl(X, K, 'drift')[-1]:+.2g} {V[K]['unit']} for {VAR[K][1]}" for K in ("T850", "Z500", "WS850") if K in V and ok(f"clim:{K}")]
        T["climate"] = (f"2 m temperature and precipitation are not applicable: {X.name} does not produce them." if X.why("T2m") else "")
        if dr: T["climate"] += f" After {D} days the global mean departs from the ERA5 1991–2020 climatology of the same days by {join(dr)}."
    T["detail"] = f"Not measured: {X.why('truth:ke250')}."
    head = []
    if ok("truth:Z500", "clim:Z500"): head.append(f"Useful for 500 hPa height up to day {n(gl(X, 'Z500', 'useful'))}")
    elif oo: head.append(f"Start {oo[0]} outside ERA5's range")
    if ok("clim:T2m"): head.append(f"{gl(X, 'T2m', 'drift')[-1]:+.2f} K in 2 m temperature after {D} days")
    elif ok("clim:T850"): head.append(f"{gl(X, 'T850', 'drift')[-1]:+.2f} K at 850 hPa after {D} days")
    T["headline"] = ", ".join(head) or X.title
    return T


def readouts(m, X, d):
    D = m["days"]; Rr = lambda v, k: P.ruler(v, *SCALE[k]); out = []; ok = lambda *k: not X.why(*k)
    out.append(("Useful range, Z500", n(gl(X, "Z500", "useful")), "days", "anomaly correlation above 0.6", Rr(gl(X, "Z500", "useful"), "useful"), "") if ok("truth:Z500", "clim:Z500")
               else ("Useful range, Z500", "n/a", "", X.why("truth:Z500", "clim:Z500"), Rr(None, "useful"), "na"))
    out.append(("First 6 hours, Z500", f"{d['shock_m']:+.1f}", "m", "global mean", Rr(abs(d["shock_m"]), "shock"), "") if "shock_m" in d
               else ("First 6 hours, Z500", "n/a", "", f"{hours(m)} output: not resolved", Rr(None, "shock"), "na"))
    out.append(("Spread / error, day 5", n(gl(X, "Z500", "ratio")[4], 2), "", "Z500; 1 is a calibrated ensemble", Rr(gl(X, "Z500", "ratio")[4], "ratio"), "") if ok("truth:Z500", "ens")
               else ("Spread / error, day 5", "n/a", "", X.why("truth:Z500", "ens"), Rr(None, "ratio"), "na"))
    out.append((f"2 m temperature, day {D}", f"{gl(X, 'T2m', 'drift')[-1]:+.2f}", "K", "global mean minus ERA5 climatology", Rr(gl(X, "T2m", "drift")[-1], "drift"), "") if ok("clim:T2m")
               else (f"2 m temperature, day {D}", "n/a", "", X.why("clim:T2m"), Rr(None, "drift"), "na"))
    return "".join(f'<div class="{c}"><div class="k">{E(k)}</div><div class="v">{E(v)}<small>{E(u)}</small></div>{r}<div class="s">{E(s)}</div></div>' for k, v, u, s, r, c in out)


# ---------------- pages ----------------
def scorecard(m, F, credits):
    X = Facts(m, credits); g, d = charts(m, F, X); T = texts(m, X, d); D = m["days"]; MC = P.MODEL[X.family]; md, ic = X.md, X.ic
    S = len(m["starts"]); run_date = re.sub(r".*_(\d{4})(\d{2})(\d{2})T.*", r"\1-\2-\3", m["run"])
    sid = f"AIUQ-SC-{m['expid'].upper()}-{re.sub(r'[^A-Z0-9]', '', m['ics'].upper())}"
    cr = {"model": md, "ics": ic, "extra": [credits["ics"][k] for k in credits["always"] if k != m["ics"]], "framework": credits["framework"]}
    doi = lambda c: f'<a href="https://doi.org/{E(c["doi"])}">doi:{E(c["doi"])}</a>'
    status = '<span class="pill ok"><i></i>Verified against ERA5</span>' if X.verifiable else '<span class="pill no"><i></i>No truth for these dates</span>'
    meta = status + "".join(f'<span class="pill">{E(x)}</span>' for x in ["Ensemble" if X.ensemble else "Deterministic", f"{m['members']} member" + ("s" if X.ensemble else ""), f"{S} start dates", f"{D} days"]) + f'<code>{E(X.ckpt)}</code>'
    sim = m["timing"]["sim_s"]; y0, y1 = m["starts"][0][:4], m["starts"][-1][:4]
    about = [("Model", [md["developer"], X.grid, f"weights {md['licence']}"]), ("Initial conditions", [ic["provider"], ic.get("detail", ""), f"data {ic['licence']}"]),
             ("Test", [f"{S} hindcasts, {y0}" + (f"–{y1}" if y1 != y0 else ""), f"{m['members']} member" + ("s" if X.ensemble else "") + f", {D} days", f"{sim / D:.1f} s per day and member" if sim else ""])]
    ab = "".join(f'<div><h4>{E(h)}</h4><p>{"<br>".join(E(x) for x in xs if x)}</p></div>' for h, xs in about)
    ab += f'<div><h4>Cite</h4><p>{doi(md)}<br>{doi(ic)}<br>full references on page 4</p></div>'
    hero_cap = ("Where the forecasts end up warmer or colder than ERA5 after 20–30 days." if X.verifiable else "Where the starting state is outside anything ERA5 recorded for that day of the year.")

    def page(i, body):
        head = (f'<header class="rh">{lockup()}<div class="who"><i style="background:{MC}"></i><b>{E(X.title)}</b><span>from {E(ic["short"])}</span></div>'
                f'<code>{E(sid)}</code></header>' if i > 1 else "")
        return (f'<section class="page p{i}">{head}{body}<footer class="foot"><span>{E(X.title)} from {E(ic["short"])} · model {E(md["licence"])} · '
                f'initial conditions {E(ic["licence"])}</span><span>AIUQ · <code>{E(m["commit"])}</code> · {E(run_date)} · page {i} of 4</span></footer></section>')

    nf = X.n_fields or "?"
    origin = (f'<div class="org"><h4>The {nf} input fields</h4><div class="bar"><i class="a" style="flex:1"></i></div>'
              f'<div class="lg"><span><i class="a"></i><b>{nf}</b> {E(ic["short"])}</span></div></div>')
    p1 = page(1, f'<div class="top">{lockup()}<code>{E(sid)}</code></div>'
                 f'<div class="title"><div><h1{' style="font-size:36px"' if len(X.title) > 24 else ""}><i style="background:{MC}"></i>{E(X.title)}</h1><div class="from">started from {E(ic["long"])}</div>'
                 f'<div class="meta">{meta}</div></div><div class="pl"><span>{f"{m['members']} members of Z500, one start" if X.ensemble else "Z500 of one forecast"} (global mean minus ERA5, m)</span>{g["plume"]}</div></div>'
                 f'{fg(g["hero"], hero_cap, "hero")}<div class="ro">{readouts(m, X, d)}</div>'
                 f'<div class="sum"><h3>{E(T["headline"])}.</h3>{g["byvar"]}</div><div class="about">{ab}</div>'
                 f'<p class="how"><i class="pt"></i>measured value <i class="idl"></i>ideal value. Grey: not applicable or not measured yet. Fixed scales, the same in every AIUQ scorecard.</p>')
    p2 = page(2, sec(1, "The start", T["ood"], 0, 0, D, origin)
              + f'<div class="g2">{fg(g["ood"], "Where the start is outside what ERA5 recorded for that day.")}{fg(g["strips"], "Each dot is a grid point placed in the ERA5 range for that day; coral dots are outside it.")}'
              f'{fg(g["soil"], "The least usual field of the start.")}{fg(g["shock"], "Where the model changes the start most in its first step.")}</div>'
              + sec(2, "The first days", T["shock"], 0, 5, D) + fg(g["shock_ts"], "The grey band is the size of ERA5's own change from one analysis to the next."))
    p3 = page(3, sec(3, "The forecast", T["skill"], 1, 15, D) + f'<div class="g2">{fg(g["acc"], "Useful means an anomaly correlation above 0.6 against ERA5.")}{fg(g["spread_error"], "The coral area is spread the ensemble lacks.")}'
              f'{fg(g["rmse"], "Where the day-5 error is largest.")}{fg(g["ratio"], T["calib"])}{fg(g["rank"], "Tall outer bars: ERA5 often falls outside the ensemble.")}'
              f'{fg(g["reliability"], "On the diagonal, forecast probabilities match what happened.")}</div>' + fg(g["spectra"], T["detail"]))
    p4 = page(4, sec(4, "The climate", T["climate"], 20, 30, D) + fg(g["drift"], "Lines are means over the start dates; bands span them.")
              + f'<div class="g2">{fg(g["bias_t2m"], "2 m temperature after 20–30 days.")}{fg(g["bias_tp"], "Precipitation after 20–30 days.")}</div>'
              f'<div class="sec"><div class="st"><span class="num">5</span><h2>Credits and licences</h2></div><div class="row"><p>Cite the model and the data when you use these results. Licences cover the model weights and the data; results derived from them carry the same attribution duties.</p></div></div>'
              + credits_table(m, cr))
    return p1 + p2 + p3 + p4, X


def stem_of(m): return f"{m['expid']}__{m['checkpoint'].rsplit('.', 1)[0]}__{m['ics']}"


def main(ext, stem=None):
    m = json.load(open(f"{ext}/metrics.json")); F = dict(np.load(f"{ext}/fields.npz")); credits = yaml.safe_load(open(HERE / "credits.yml"))
    body, X = scorecard(m, F, credits); stem = stem or stem_of(m); css = (HERE / "scorecard.css").read_text() + NA_CSS
    out = HERE / f"scorecard_{stem}.html"
    out.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{E(X.title)} from {E(X.ic["short"])}: AIUQ scorecard</title>'
                   f'{FONTS}<style>{css}</style></head><body class="print">{body}</body></html>')
    print(out)
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
