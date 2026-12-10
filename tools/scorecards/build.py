"""AIUQ scorecard in the "Overlap" identity (docs/brand/README.md).
python build.py metrics/<stem>.json ...  ->  scorecard_<stem>.html (A4, printed to PDF by headless Chrome).
Each scorecard reads only its own metrics file and credits.yml. Fields are synthetic stand-ins (figures.Fields)."""
import json, sys, pathlib, zlib, html
import numpy as np, yaml
from figures import Fields, rank_regions, LAT, gmean
from old import Text, n, plural, credits_table
import plot as P
from plot import Chart, INK, MUT, LINE, MIST, CORAL, CORAL_D, AZURE, ACTION, REF, tx

HERE = pathlib.Path(__file__).parent; E = html.escape
MARK = ('<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="24" cy="24" r="15.5" fill="#1e9bff" opacity=".82"/><circle cx="40" cy="24" r="15.5" fill="#ff6b57" opacity=".82"/>'
        '<circle cx="24" cy="40" r="15.5" fill="#36c98e" opacity=".82"/><circle cx="40" cy="40" r="15.5" fill="#ffc233" opacity=".82"/><circle cx="32" cy="32" r="4.5" fill="#14213d"/></svg>')
FAMILY = {"aifs": "AIFS", "aurora": "Aurora", "neuralgcm": "NeuralGCM", "weathernext": "WeatherNext", "ace": "ACE"}
SCALE = {"useful": (0, 12, None), "ood": (0, 10, 0), "shock": (0, 15, 0), "ratio": (0.4, 1.6, 1.0), "drift": (-2, 2, 0)}
HW, FW = 343, 706
REG = {"NH extratropics": CORAL_D, "global": INK, "tropics": ACTION}   # regions are not models: brand ink, coral, action blue


def family(m):
    k = m["checkpoint_id"].split("_")[0]; return k if k in P.MODEL else "aifs"


def charts(m, F, rng, d):
    ver = m["verifiable"]; D = m["protocol"]["days"]; MC = P.MODEL[family(m)]; g = {}
    ood = F.ood(); r_ood = rank_regions(ood); bt = F.bias_t2m(); r_bt = rank_regions(bt)
    d["ood_regions"] = [x[0] for x in r_ood]; d["bias_regions"] = [(x[0], round(x[1], 1)) for x in r_bt]
    T2 = dict(edges=[0.5, 1, 1.5, 2, 3], ends=("colder", "warmer"), unit="K")
    OO = dict(edges=[1, 2, 4, 6, 8, 10, 12, 16], kind="seq", unit="%", fmt="{:.0f}")
    if ver: g["hero"] = P.cmap(bt, 640, title="2 m temperature, forecast days 20–30, minus ERA5 (K)", regions=r_bt, **T2)
    else: g["hero"] = P.cmap(ood, 640, title="Share of variables × levels outside the ERA5 1991–2020 range at the start (%)", regions=r_ood, **OO)
    g["ood"] = P.cmap(ood, HW, title="Outside the ERA5 1991–2020 range (%)", regions=r_ood[:2], **OO)
    g["soil"] = P.cmap(F.soil_z(), HW, [0.5, 1, 2, 3, 4], "Top soil moisture against ERA5 (standard deviations)", flip=True, ends=("drier", "wetter"), land_only=True)
    g["shock"] = P.cmap(F.shock(), HW, [0.25, 0.5, 1, 1.5, 2], "T850 change in the first 6 h minus ERA5's (K)", ends=("colder", "warmer"))
    g["bias_t2m"] = P.cmap(bt, HW, title="2 m temperature, days 20–30, minus ERA5 climatology (K)", regions=r_bt[:2], **T2)
    g["bias_tp"] = P.cmap(F.bias_tp(), HW, [0.5, 1, 1.5, 2, 2.5], "Precipitation, days 20–30, minus ERA5 climatology (mm/day)", flip=True, ends=("drier", "wetter"))

    # start against the ERA5 range, by variable
    vars_ = ["T850", "Z500", "Q850", "SST", "Soil moisture", "Snow depth", "Sea ice"]; k = min(1.0, m["ood_pct"] / 6)
    W, H = HW, 214; X = lambda q: 92 + (q + 2.6) / 5.2 * (W - 132); o = [f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="Start values against the ERA5 range">']
    for i, v in enumerate(vars_):
        y = 12 + i * 25; sh_ = {"Soil moisture": 0.9, "Snow depth": 0.6, "Sea ice": 0.5}.get(v, 0.1) * k
        w = {"Soil moisture": 1.4, "Snow depth": 1.6}.get(v, 0.9) * (0.5 + 0.5 * k)
        xs = np.clip(rng.normal(sh_, w * 0.45, 320), -2.5, 2.5); ys = y + rng.uniform(-7, 7, 320); ins = np.abs(xs) <= 1
        o.append(f'<rect x="{X(-1):.1f}" y="{y - 10}" width="{X(1) - X(-1):.1f}" height="20" rx="10" fill="{MIST}" stroke="{LINE}" stroke-width=".8"/>' + tx(84, y + 3.5, v, "b", "end"))
        for sel, c, sw, op in ((ins, MC, 1.6, .45), (~ins, CORAL, 2.6, 1)):
            o.append('<path d="' + "".join(f"M{X(a):.1f},{b:.1f}h.01" for a, b in zip(xs[sel], ys[sel])) + f'" stroke="{c}" stroke-width="{sw}" stroke-linecap="round" opacity="{op}"/>')
        p = 100 * (~ins).mean(); o.append(tx(W, y + 3.5, f"{p:.0f} %", "b" if p >= 5 else "t", "end", CORAL_D if p >= 5 else MUT))
    yb = H - 22; o.append(f'<path d="M{X(-2.6):.1f},{yb}H{X(2.6):.1f}" stroke="{MUT}" stroke-width=".8"/>')
    for q, lab in ((-1, "ERA5 min"), (0, "median"), (1, "ERA5 max")): o.append(f'<path d="M{X(q):.1f},{yb}v4" stroke="{MUT}" stroke-width=".8"/>' + tx(X(q), yb + 14, lab, "t", "middle"))
    g["strips"] = "".join(o) + "</svg>"

    # first days
    t = np.arange(0.25, 5.01, 0.25); s = m["shock_m"]
    fc = np.r_[s, -0.66 * s, 0.45 * s, -0.28 * s, 0.18 * s, -0.1 * s, 0.06 * s, rng.normal(0, 0.45, len(t) - 7)] if s > 3 else rng.normal(0, 0.45, len(t)) + np.r_[s, np.zeros(len(t) - 1)]
    lo, hi = min(-7.5, np.floor(fc.min() / 2.5) * 2.5), max(7.5, np.ceil(fc.max() / 2.5) * 2.5)
    c = Chart(FW, 220, (0, 5), (lo, hi), m=(32, 120, 18, 30)).rect(0, 5, -5, 5, MIST).axes(range(6), np.arange(lo, hi + 0.1, 2.5), "forecast day", "Z500 change of the global mean, m per 6 h")
    c.txt(0, -5, "±5 m: ERA5's usual 6-hour change", MUT, "t", "start", 6, -5)
    c.line(t, rng.normal(0, 0.5, len(t)), REF, 1.5, end="ERA5" if ver else "ERA5, usual").line(t, fc, INK, 2.5, end="ensemble mean")
    g["shock_ts"] = c.dot(t[0], fc[0], CORAL_D).txt(t[0], fc[0], f"{s:+.1f} m in the first 6 h", CORAL_D, "b", "start", 8, 4).svg("6-hourly change of global-mean Z500")

    L = np.arange(0, 15.01, 0.1)
    if ver:
        u = m["useful_days"]["Z500"]; acc = 1 / (1 + np.exp((L - (u - 0.98)) / 1.7)) ** 0.5
        c = Chart(HW, 168, (0, 15), (0, 1)).axes(range(0, 16, 3), [0, 0.2, 0.4, 0.6, 0.8, 1], "forecast day", "Anomaly correlation, Z500").hline(0.6, MUT, 1, "0.6 useful")
        c.line(L, np.exp(-L / 2.2), REF, 1.5, end="persistence").line(L, acc, MC, 2, end=FAMILY[family(m)]).dot(u, 0.6, CORAL_D)
        g["acc"] = c.txt(u, 0.6, f"day {u:.1f}", CORAL_D, "b", "start", 6, -8).svg("Anomaly correlation against ERA5")
        r5 = m["spread_error"]["Z500"]; e = 10 + 70 * (1 - np.exp(-L / 6)); sp = e * np.clip(r5 - 0.1 + 0.15 * L / 15, 0, 1.05)
        c = Chart(HW, 168, (0, 15), (0, 80)).axes(range(0, 16, 3), range(0, 81, 20), "forecast day", "Z500, m").band(L, sp, e, CORAL, 0.3)
        g["spread_error"] = c.line(L, e, INK, 2.5, end="error").line(L, sp, MC, 2, end="spread").svg("Spread and error")
        rm = F.rmse(); r_rm = rank_regions(rm, 2)
        g["rmse"] = P.cmap(rm, HW, [10, 20, 30, 40, 50, 60, 80, 100], "Z500 error of the ensemble mean at day 5 (m)", kind="seq", regions=r_rm, unit="m", fmt="{:.0f}")
        ra = F.ratio(); r_ra = rank_regions(ra - 1, 2); d["ratio_regions"] = [(x[0], round(x[1] + 1, 2)) for x in r_ra]
        g["ratio"] = P.cmap(ra, HW, [0.05, 0.1, 0.2, 0.3, 0.4], "Spread / error of Z500 at day 5 (1 = calibrated)", center=1.0, ends=("narrow", "wide"), lfmt="{:.2f}")
        nm = m["protocol"]["members"]; o = [f'<svg viewBox="0 0 {HW} 168" class="fx" role="img" aria-label="Rank histograms">', tx(0, 9, "Rank of ERA5 among the members, T850", "l")]
        for j, (dd, cc) in enumerate([(3, 0.9), (7, 0.35), (14, 0.06)]):
            r = np.arange(nm + 1); h = 1 + cc * ((r - nm / 2) / (nm / 2)) ** 2 + 0.05 * rng.standard_normal(nm + 1); h /= h.sum(); x0 = j * 118; ex = 1 / (nm + 1); Y = lambda v: 140 - v / 0.15 * 100
            for i, v in enumerate(h): o.append(f'<rect x="{x0 + i * 9.6:.1f}" y="{Y(v):.1f}" width="7.4" height="{140 - Y(v):.1f}" rx="2" fill="{MC}"/>')
            o.append(f'<path d="M{x0},{Y(ex):.1f}h106" stroke="{INK}" stroke-width="1"/><path d="M{x0},140h106" stroke="{MUT}" stroke-width=".8"/>' + tx(x0, 28, f"day {dd}", "b") + tx(x0, 153, "lowest", "t") + tx(x0 + 106, 153, "highest", "t", "end"))
        o.append(tx(HW, 167, "ink line: a flat histogram, as from a calibrated ensemble", "t", "end")); g["rank"] = "".join(o) + "</svg>"
        p = np.linspace(0.05, 0.95, 10); ob = 0.5 + (p - 0.5) * 0.8 + 0.02
        c = Chart(HW, 168, (0, 1), (0, 1), m=(110, 93, 18, 30)).axes([0, 0.5, 1], [0, 0.5, 1], "forecast probability", "T2m above its 90th percentile, day 7: observed frequency")
        c.line([0, 1], [0, 1], REF, 1.5, end="perfect").line(p, ob, MC, 2, end=FAMILY[family(m)])
        for a, b in zip(p, ob): c.dot(a, b, MC, 2.4)
        g["reliability"] = c.svg("Reliability diagram")
    else:
        LL = np.arange(0, D + 0.01, 0.1); sat = m["spread_sat_pct"] / 100; s2 = 72 * sat * (1 - np.exp(-LL / 4.2)) + 6 * np.exp(-LL / 0.7)
        c = Chart(FW, 165, (0, D), (0, 90), m=(32, 160, 18, 30)).axes(range(0, D + 1, 5), range(0, 91, 30), "forecast day", "Z500 spread, m, northern extratropics")
        c.hline(72, REF, 1.5, "ERA5 day-to-day variability").line(LL, s2, MC, 2, end=f"spread, {m['spread_sat_pct']} % at day {D}").dot(D, s2[-1], MC)
        g["spread_sat"] = c.svg("Spread growth")
        sv = 0.16 * F.noise(5) - 0.28 * np.exp(-(LAT / 14) ** 2) + 0.1 * np.exp(-((np.abs(LAT) - 50) / 12) ** 2); sv = sv - gmean(sv) + sat
        g["spread_map"] = P.cmap(sv, 560, [0.05, 0.1, 0.2, 0.3, 0.4], f"Z500 spread at day {D} over ERA5 day-to-day variability (1 = as variable as ERA5)", center=1.0, ends=("narrower", "wider"), lfmt="{:.2f}")

    # climate
    dd = np.arange(0, D + 1); top = max(0.6, np.ceil(max(m["drift"].values()) * 5 + 0.5) / 5)
    c = Chart(FW, 230, (0, D), (-0.2, top), m=(32, 150, 18, 30)).axes(range(0, D + 1, 5), np.arange(-0.2, top + 0.01, 0.2), "forecast day", "2 m temperature minus ERA5 climatology, K", yf="{:+.1f}").hline(0, MUT, 0.8)
    for lab, col in REG.items():
        end = m["drift"][lab]; mm = end * (1 - np.exp(-dd / 9)) / (1 - np.exp(-D / 9)); sd = 0.05 + 0.12 * np.sqrt(dd / D)
        c.band(dd, mm - sd, mm + sd, col).line(dd, mm, col, 2.5 if lab == "global" else 2, end=f"{end:+.2f} K  {lab}")
    g["drift"] = c.svg("Drift of 2 m temperature")
    er = m["eff_res_km"]; kc = 20000 / er; kk = np.geomspace(3, 300, 120)
    c = Chart(FW, 170, (3, 300), (0, 1.15), m=(32, 80, 22, 30), xlog=True).axes([4, 10, 40, 100, 280], [0, 0.25, 0.5, 0.75, 1], "wavelength, km", "Kinetic energy at 250 hPa, relative to ERA5", xlab=["10 000", "4 000", "1 000", "400", "140"])
    c.hline(1, REF, 1.5).vline(kc, CORAL_D, 1).txt(kc, 1.15, f"effective resolution ≈ {er} km", CORAL_D, "b", "end", -6, 10)
    for dday, op in ((1, .45), (5, .7), (10, 1)): c.line(kk, np.exp(-(kk / (kc * (1.9 - 0.09 * dday))) ** 2.2), MC, 2, op, end=f"day {dday}")
    g["spectra"] = c.svg("Energy spectra relative to ERA5")
    g["plume"] = P.plume(m, rng, MC); g["byvar"] = byvar(m, MC)
    return g


def byvar(m, MC):
    """Page-1 graphic by variable: start, useful range, calibration, departure at the last day. Fixed scales."""
    ver = m["verifiable"]; D = m["protocol"]["days"]; W, H = FW, 176
    rows = [("T2m", "2 m temperature"), ("T850", "850 hPa temperature"), ("Z500", "500 hPa height"), ("WS850", "850 hPa wind"), ("TP", "Precipitation")]
    cols = [(150, 262, "Start outside ERA5's range", "0", "10 %"), (300, 424, "Useful range", "0", "12 days"), (462, 566, "Spread / error, day 5", "0.4", "1.6"), (604, 706, f"Departure at day {D}", "−", "+")]
    o = [f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="Results by variable">',
         f'<defs><pattern id="hx" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0,0V6" stroke="{LINE}" stroke-width="2.4"/></pattern></defs>']
    for x0, x1, t, a, b in cols: o.append(tx(x0, 10, t, "l") + tx(x0, H - 2, a, "t") + tx(x1, H - 2, b, "t", "end") + f'<path d="M{x0},{H - 14}H{x1}" stroke="{MUT}" stroke-width=".8"/>')
    BS = {"K": 2, "m": 30, "m/s": 2, "mm/day": 2}
    pill = lambda x, y, w, c: f'<rect x="{x:.1f}" y="{y - 5}" width="{max(w, 0):.1f}" height="10" rx="5" fill="{c}"/>'
    for i, (kv, lab) in enumerate(rows):
        y = 34 + i * 25; o.append(tx(0, y + 4, lab, "b") + f'<path d="M0,{y + 13}H{W}" stroke="{LINE}" stroke-width=".8"/>')
        x0, x1 = cols[0][:2]; v = m["ood_vars"][kv]; full = x1 - x0 - 34
        o.append(pill(x0, y, full, MIST) + pill(x0, y, max(10, 10 + min(v, 10) / 10 * (full - 10)), CORAL) + tx(x1, y + 3.5, f"{v:.1f}", "t", "end", INK))
        if ver:
            x0, x1 = cols[1][:2]; v = m["useful_days"][kv]; full = x1 - x0 - 34
            o.append(pill(x0, y, full, MIST) + pill(x0, y, min(v, 12) / 12 * full, MC) + tx(x1, y + 3.5, f"{v:.1f}", "t", "end", INK))
            x0, x1 = cols[2][:2]; v = m["spread_error"][kv]; X = lambda q: x0 + 5 + (q - 0.4) / 1.2 * (x1 - x0 - 44)
            o.append(pill(x0, y, x1 - x0 - 34, MIST) + f'<path d="M{X(1):.1f},{y - 7}v14" stroke="{INK}" stroke-width="2" stroke-linecap="round"/>'
                     f'<circle cx="{X(min(max(v, 0.4), 1.6)):.1f}" cy="{y}" r="5" fill="{CORAL}" stroke="#fff" stroke-width="1.8"/>' + tx(x1, y + 3.5, f"{v:.2f}", "t", "end", INK))
        x0, x1 = cols[3][:2]; v, u = m["bias_30"][kv]; half = (x1 - x0 - 58) / 2; xc = x0 + half; w = max(-1, min(1, v / BS[u])) * half
        o.append(pill(x0, y, 2 * half, MIST) + f'<rect x="{min(xc, xc + w):.1f}" y="{y - 5}" width="{abs(w):.1f}" height="10" fill="{CORAL if v > 0 else AZURE}"/>'
                 f'<path d="M{xc},{y - 8}v16" stroke="{INK}" stroke-width="1"/>' + tx(x1, y + 3.5, f"{v:+.2g} {u}", "t", "end", INK))
    if not ver:
        x0, x1 = cols[1][0], cols[2][1] - 34
        o.append(f'<rect x="{x0}" y="22" width="{x1 - x0}" height="{H - 40}" rx="14" fill="url(#hx)"/><rect x="{(x0 + x1) / 2 - 76:.1f}" y="70" width="152" height="34" rx="17" fill="#fff" stroke="{LINE}"/>'
                 + tx((x0 + x1) / 2, 85, "Not measured", "b", "middle") + tx((x0 + x1) / 2, 97, "no truth for these dates", "t", "middle"))
    return "".join(o) + "</svg>"


def readouts(m):
    D = m["protocol"]["days"]; R = lambda v, k: P.ruler(v, *SCALE[k])
    if m["verifiable"]:
        a = ("Useful range, Z500", n(m["useful_days"]["Z500"]), "days", "anomaly correlation above 0.6", R(m["useful_days"]["Z500"], "useful"))
        c = ("Spread / error, day 5", n(m["spread_error"]["Z500"], 2), "", "Z500; 1 is a calibrated ensemble", R(m["spread_error"]["Z500"], "ratio"))
    else:
        a = ("Start outside ERA5's range", n(m["ood_pct"]), "%", "variables × levels, 1991–2020", R(m["ood_pct"], "ood"))
        c = ("Spread / error", "n/a", "", "no truth for these dates", R(None, "ratio"))
    b = ("First 6 hours, Z500", n(m["shock_m"]), "m", f"global mean; settles in {plural(m['settle_days'], 'day')}", R(m["shock_m"], "shock"))
    e = (f"2 m temperature, day {D}", f"{m['drift']['global']:+.2f}", "K", "global mean minus ERA5 climatology", R(m["drift"]["global"], "drift"))
    return "".join(f'<div><div class="k">{E(k)}</div><div class="v">{E(v)}<small>{E(u)}</small></div>{r}<div class="s">{E(s)}</div></div>' for k, v, u, s, r in (a, b, c, e))


def lockup(): return f'<div class="lock">{MARK}<b>AIUQ</b><span>Scorecard</span></div>'


def page(m, i, body, cr):
    fam = family(m)
    head = (f'<header class="rh">{lockup()}<div class="who"><i style="background:{P.MODEL[fam]}"></i><b>{E(m["model"])}</b><span>from {E(m["ics_short"])}</span></div>'
            f'<code>{E(m["id"])}</code></header>' if i > 1 else "")
    return (f'<section class="page p{i}">{head}{body}<footer class="foot"><span>{E(m["model"])} from {E(m["ics_short"])} · model {E(cr["model"]["licence"])} · '
            f'initial conditions {E(cr["ics"]["licence"])}</span><span>AIUQ {E(m["release"])} · <code>{E(m["commit"])}</code> · {E(m["date"])} · page {i} of 4</span></footer></section>')


def sec(num, title, lead, d0, d1, D, aside=""):
    return (f'<div class="sec"><div class="st"><span class="num">{num}</span><h2>{E(title)}</h2><div class="lc">{P.locator(d0, d1, D)}</div></div>'
            f'<div class="row"><p>{E(lead)}</p>{aside}</div></div>')


def origin(m):
    f = m["fields"]; parts = [(f["source"], m["ics_short"], "a"), (f["static"], "static file", "b"), (f["climatology"], "ERA5 climatology", "c")]
    return (f'<div class="org"><h4>The {f["total"]} input fields</h4><div class="bar">' + "".join(f'<i class="{c}" style="flex:{v}"></i>' for v, _, c in parts if v)
            + '</div><div class="lg">' + "".join(f'<span><i class="{c}"></i><b>{v}</b> {E(l)}</span>' for v, l, c in parts if v) + "</div></div>")


def fg(svg, cap, cls=""):
    return f'<figure class="{cls}">{svg}<figcaption>{E(cap)}</figcaption></figure>'


def scorecard(stem, m, credits):
    cr = {"model": credits["models"][m["checkpoint_id"]], "ics": credits["ics"][m["ics_key"]],
          "extra": [credits["ics"][k] for k in credits["always"] if k != m["ics_key"]], "framework": credits["framework"]}
    rng = np.random.default_rng(zlib.crc32(stem.encode())); d = {}; g = charts(m, Fields(m, stem), rng, d); T = Text(m, d)
    ver = m["verifiable"]; p = m["protocol"]; D = p["days"]; md, ic = cr["model"], cr["ics"]; MC = P.MODEL[family(m)]
    doi = lambda c: f'<a href="https://doi.org/{E(c["doi"])}">doi:{E(c["doi"])}</a>'
    status = '<span class="pill ok"><i></i>Verified against ERA5</span>' if ver else '<span class="pill no"><i></i>No truth for these dates</span>'
    meta = status + "".join(f'<span class="pill">{E(x)}</span>' for x in ["Ensemble" if m["ensemble"] else "Deterministic", f"{p['members']} members", f"{p['dates']} start dates", f"{D} days"]) + f'<code>{E(m["checkpoint"])}</code>'
    about = [("Model", [md["developer"], md.get("grid", ""), f"weights {md['licence']}"]), ("Initial conditions", [ic["provider"], ic.get("detail", ""), f"data {ic['licence']}"]),
             ("Test", [f"{p['dates']} hindcasts, {p['first'][:4]}", f"{p['members']} members, {D} days", f"{m['timing']['sim_s_per_day']} s per day and member"])]
    ab = "".join(f'<div><h4>{E(h)}</h4><p>{"<br>".join(E(x) for x in xs if x)}</p></div>' for h, xs in about)
    ab += f'<div><h4>Cite</h4><p>{doi(md)}<br>{doi(ic)}<br>full references on page 4</p></div>'
    hero_cap = ("Where the forecasts end up warmer or colder than ERA5 after 20–30 days." if ver
                else "Where the starting state is outside anything ERA5 recorded for that day of the year.")
    p1 = page(m, 1, f'<div class="top">{lockup()}<code>{E(m["id"])}</code></div>'
              f'<div class="title"><div><h1><i style="background:{MC}"></i>{E(m["model"])}</h1><div class="from">started from {E(m["ics"])}</div>'
              f'<div class="meta">{meta}</div></div><div class="pl"><span>{p["members"]} members of Z500, one start</span>{g["plume"]}</div></div>'
              f'{fg(g["hero"], hero_cap, "hero")}<div class="ro">{readouts(m)}</div>'
              f'<div class="sum"><h3>{E(T.headline())}.</h3>{g["byvar"]}</div><div class="about">{ab}</div>'
              f'<p class="how"><i class="pt"></i>measured value <i class="idl"></i>ideal value, where there is one. Scales are fixed and the same in every AIUQ scorecard; every number comes from this test alone.</p>', cr)
    p2 = page(m, 2, sec(1, "The start", T.ood(), 0, 0, D, origin(m))
              + f'<div class="g2">{fg(g["ood"], "Share of variables and levels outside what ERA5 recorded for that day.")}{fg(g["strips"], "Each dot is a grid point placed in the ERA5 range for that day; coral dots are outside it.")}'
              f'{fg(g["soil"], "The least usual field of the start.")}{fg(g["shock"], "Where the model changes the start most in its first step.")}</div>'
              + sec(2, "The first days", T.shock(), 0, 5, D) + fg(g["shock_ts"], "The grey band is the size of ERA5's own change from one analysis to the next."), cr)
    if ver:
        b3 = (sec(3, "The forecast", T.skill(), 1, 15, D) + f'<div class="g2">{fg(g["acc"], "Useful means an anomaly correlation above 0.6 against ERA5.")}{fg(g["spread_error"], "The coral area is spread the ensemble lacks.")}'
              f'{fg(g["rmse"], "Where the day-5 error is largest.")}{fg(g["ratio"], T.calib())}{fg(g["rank"], "Tall outer bars: ERA5 often falls outside the ensemble.")}'
              f'{fg(g["reliability"], "On the diagonal, forecast probabilities match what happened.")}</div>' + fg(g["spectra"], T.detail()))
    else:
        b3 = (sec(3, "The forecast", T.skill(), 1, 15, D) + f'<div class="nt"><b>Not measured here.</b> Useful range, error maps, rank histograms and reliability need the weather that actually happened. '
              f'{E(m["ics_short"])} gives the state of a climate simulation, so each forecast has nothing to be compared with. Two things can still be measured: whether the ensemble spreads as much as ERA5 varies, and how much detail the fields keep.</div>'
              + fg(g["spread_sat"], "A healthy ensemble levels off near the grey line.") + fg(g["spread_map"], "Where the ensemble is narrower or wider than the weather varies in ERA5.", "mid") + fg(g["spectra"], T.detail()))
    p3 = page(m, 3, b3, cr)
    p4 = page(m, 4, sec(4, "The climate", T.climate(), 20, 30, D) + fg(g["drift"], "Lines are means over the start dates; bands span them.")
              + f'<div class="g2">{fg(g["bias_t2m"], "2 m temperature after 20–30 days.")}{fg(g["bias_tp"], "Precipitation after 20–30 days.")}</div>'
              f'<div class="sec"><div class="st"><span class="num">5</span><h2>Credits and licences</h2></div><div class="row"><p>Cite the model and the data when you use these results. Licences cover the model weights and the data; results derived from them carry the same attribution duties.</p></div></div>'
              + credits_table(m, cr), cr)
    return p1 + p2 + p3 + p4


FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@600;700&family=Figtree:ital,wght@0,400;0,600;1,400&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">')


def main(files):
    credits = yaml.safe_load(open(HERE / "credits.yml")); css = (HERE / "scorecard.css").read_text()
    for f in files:
        stem = pathlib.Path(f).stem; m = json.load(open(f)); body = scorecard(stem, m, credits)
        (HERE / f"scorecard_{stem}.html").write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{E(m["model"])} from {E(m["ics_short"])}: AIUQ scorecard</title>{FONTS}<style>{css}</style></head><body class="print">{body}</body></html>')
    print("built", len(files))


if __name__ == "__main__":
    main(sys.argv[1:])
