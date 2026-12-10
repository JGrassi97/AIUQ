"""Build AIUQ scorecards ("map and numbers" design) from metrics files.

python build.py metrics/<stem>.json ...
  -> scorecard_<stem>.html   the A4 document (print it with headless Chrome for the PDF)
  -> index.html              a viewer with every scorecard built in this run
Each scorecard reads only its own metrics file, fig/<stem>/ and the shared credits.yml.
"""
import json, sys, pathlib, html, re
import yaml

HERE = pathlib.Path(__file__).parent
E = html.escape
LOGO = ('<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><rect width="64" height="64" rx="16" '
        'fill="#0b1729"/><path d="M12 43 27 17h10l15 26H41l-9-17-9 17Z" fill="#5ce0cd"/><circle cx="32" cy="45" r="5" fill="#fff"/></svg>')
# fixed scales of the four headline numbers: (min, max, ideal or None)
SCALE = {"useful": (0, 12, None), "ood": (0, 10, 0), "shock": (0, 15, 0), "ratio": (0.4, 1.6, 1.0), "drift": (-2, 2, 0)}


def n(x, d=1): return f"{x:.{d}f}"
def plural(x, w): return f"{x:g} {w}{'' if x == 1 else 's'}"
def join(xs): return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# ---------------- sentence templates: measurements only, no judgement words ----------------
class Text:
    def __init__(self, m, d):
        self.m, self.d = m, d

    def fields(self):
        f = self.m["fields"]; src = self.m["ics_short"]
        if f["static"] + f["climatology"] == 0:
            return f"All {f['total']} standard fields of the start come from {src}."
        return (f"{f['source']} of the {f['total']} standard fields come from {src}; {f['static']} are taken from the static "
                f"support file and {f['climatology']} from the ERA5 climatology.")

    def ood(self):
        return (f"{n(self.m['ood_pct'])} % of the starting state lies outside the range ERA5 had on that day of the year "
                f"in 1991–2020, most of it over {join(self.d['ood_regions'])}.")

    def shock(self):
        m = self.m
        return f"Global-mean Z500 moves {n(m['shock_m'])} m in the first 6 hours and settles after {plural(m['settle_days'], 'day')}."

    def skill(self):
        m = self.m
        if not m["verifiable"]:
            return ("The initial conditions are a climate-model state, not the analysis of a real day, so the forecasts "
                    "cannot be compared with what happened: useful range and ensemble calibration are not measured.")
        u, r = m["useful_days"], m["spread_error"]
        return (f"Against ERA5 the ensemble mean keeps an anomaly correlation above 0.6 for {n(u['Z500'])} days for 500 hPa "
                f"height, {n(u['T2m'])} for 2 m temperature and {n(u['TP'])} for precipitation.")

    def calib(self):
        m = self.m; r = m["spread_error"]; rr = self.d.get("ratio_regions", [])
        s = (f"At day 5 the spread is {n(r['Z500'], 2)} times the error of the ensemble mean for Z500 "
             f"(1 is a calibrated ensemble) and {n(r['TP'], 2)} for precipitation.")
        if rr: s += f" The lowest values are over {join([x[0] for x in rr])}."
        return s

    def climate(self):
        m = self.m; dr = m["drift"]; D = m["protocol"]["days"]; br = self.d["bias_regions"]
        return (f"By day {D} the global-mean 2 m temperature is {dr['global']:+.2f} K from the ERA5 climatology of the same "
                f"days ({dr['NH extratropics']:+.2f} K in the northern extratropics, {dr['tropics']:+.2f} K in the tropics); "
                f"the largest departures are over {join([f'{a} ({b:+.1f} K)' for a, b in br])}.")

    def detail(self):
        m = self.m
        return (f"At day 10 the fields keep {m['energy_day10']} % of ERA5's kinetic energy at small scales, an effective "
                f"resolution of about {m['eff_res_km']} km.")

    def headline(self):
        m = self.m; D = m["protocol"]["days"]
        if m["verifiable"]:
            return (f"Useful for 500 hPa height up to day {n(m['useful_days']['Z500'])}, "
                    f"{m['drift']['global']:+.2f} K in 2 m temperature after {D} days")
        return (f"Starts {n(m['ood_pct'])} % outside ERA5's range and settles in {plural(m['settle_days'], 'day')}; "
                f"{m['drift']['global']:+.2f} K in 2 m temperature after {D} days")


# ---------------- page parts ----------------
def band(m, page, total):
    return (f'<header class="band"><div class="brand">{LOGO}<div><b>AIUQ</b><span>AI weather and climate models for '
            f'Uncertainty Quantification</span></div></div><div class="bid"><b>Scorecard</b><span>{E(m["id"])} · '
            f'page {page} of {total}</span></div></header>')


def foot(m, cr):
    return (f'<footer class="foot"><span>{E(m["model"])} × {E(m["ics_short"])} · {E(cr["model"]["licence"])} model, '
            f'{E(cr["ics"]["licence"])} initial conditions</span><span>AIUQ {E(m["release"])} · {E(m["commit"])} · '
            f'built {E(m["date"])}</span></footer>')


def meter(v, key, label):
    lo, hi, ideal = SCALE[key]
    if v is None:
        return '<div class="meter na"></div>'
    pos = max(0, min(100, (v - lo) / (hi - lo) * 100))
    idl = "" if ideal is None else f'<em style="left:{(ideal - lo) / (hi - lo) * 100:.1f}%"></em>'
    return (f'<div class="meter" aria-label="{E(label)} on a fixed scale from {lo:g} to {hi:g}">{idl}<i style="left:{pos:.1f}%">'
            f'</i></div><div class="scl"><span>{lo:g}</span><span>{hi:g}</span></div>')


def numbers(m):
    D = m["protocol"]["days"]
    if m["verifiable"]:
        a = (f"{n(m['useful_days']['Z500'])}", "days", "useful range of 500 hPa height", "anomaly correlation above 0.6 against ERA5", meter(m["useful_days"]["Z500"], "useful", "useful range"))
        c = (n(m["spread_error"]["Z500"], 2), "", "spread / error at day 5", "Z500 · 1 is a calibrated ensemble", meter(m["spread_error"]["Z500"], "ratio", "spread over error"))
    else:
        a = (n(m["ood_pct"]), "%", "of the start outside ERA5's range", "variables × levels, ERA5 1991–2020", meter(m["ood_pct"], "ood", "start outside range"))
        c = ("n/a", "", "spread / error", "no truth for these dates", meter(None, "ratio", ""))
    b = (n(m["shock_m"]), "m", "Z500 move in the first 6 h", f"global mean · settles in {plural(m['settle_days'], 'day')}", meter(m["shock_m"], "shock", "initial move"))
    d = (f"{m['drift']['global']:+.2f}", "K", f"2 m temperature at day {D}", "global mean minus ERA5 climatology", meter(m["drift"]["global"], "drift", "drift"))
    return "".join(f'<div class="num"><div class="v">{E(v)}<small>{E(u)}</small></div><div class="l">{E(l)}</div>'
                   f'<div class="s">{E(s)}</div>{mt}</div>' for v, u, l, s, mt in (a, b, c, d))


def about(m, cr):
    md, ic = cr["model"], cr["ics"]; p = m["protocol"]
    rows = [("Model", [md["developer"], md.get("training", ""), md.get("grid", ""), f"Weights: {md['licence']}"]),
            ("Initial conditions", [ic["provider"], ic.get("detail", ""), f"Data: {ic['licence']}"]),
            ("Test", [f"{p['dates']} hindcasts, {p['first']} to {p['last']}, one per month at 00 UTC",
                      f"{p['members']} members · {p['days']} days · daily output on 1°",
                      f"{m['platform']} · {m['timing']['sim_s_per_day']} s per day and member"])]
    out = "".join(f'<div class="ab"><h4>{E(h)}</h4><p>{"<br>".join(E(x) for x in xs if x)}</p></div>' for h, xs in rows)
    def short(c): return E(re.split(r"\)\. ", c["citation"])[0] + ")") + (f' · <a href="https://doi.org/{E(c["doi"])}">doi:{E(c["doi"])}</a>' if c.get("doi") else "")
    out += (f'<div class="ab cite"><h4>Cite</h4><p>{E(md["name"])}: {short(md)}<br>{E(ic["name"])}: {short(ic)}<br>'
            f'<span>Full references, licences and required attributions on page 4.</span></p></div>')
    return out


def fig(stem, name, cap, alt, cls=""):
    return (f'<figure class="{cls}"><img src="fig/{stem}/{name}" alt="{E(alt)}"><figcaption>{E(cap)}</figcaption></figure>')


def section(num, title, lead):
    return f'<div class="sec"><span>{num}</span><div><h3>{E(title)}</h3><p>{E(lead)}</p></div></div>'


def credits_table(m, cr):
    rows = [("Model", cr["model"]), ("Initial conditions", cr["ics"])]
    rows += [("Reference and fallback data", x) for x in cr["extra"]]
    rows.append(("Framework", cr["framework"]))
    out = []
    for role, c in rows:
        cit = E(c["citation"])
        if c.get("doi"): cit += f' <a href="https://doi.org/{E(c["doi"])}">doi:{E(c["doi"])}</a>'
        att = f'<div class="att">{E(c["attribution"])}</div>' if c.get("attribution") else ""
        lic = f'<a href="{E(c["licence_url"])}">{E(c["licence"])}</a>' if c.get("licence_url") else E(c["licence"])
        if c.get("status") == "caution": lic += ' <i class="caut" title="see note">!</i>'
        out.append(f'<tr><td><b>{E(c["name"])}</b><span>{E(role)}</span></td><td>{lic}</td><td>{cit}{att}</td></tr>')
    return f'<table class="cr"><thead><tr><th>Used here</th><th>Licence</th><th>Cite as</th></tr></thead><tbody>{"".join(out)}</tbody></table>'


def scorecard(stem, m, d, credits):
    cr = {"model": credits["models"][m["checkpoint_id"]], "ics": credits["ics"][m["ics_key"]],
          "extra": [credits["ics"][k] for k in credits["always"] if k != m["ics_key"]], "framework": credits["framework"]}
    T = Text(m, d); ver = m["verifiable"]; total = 4
    chips = [("Ensemble" if m["ensemble"] else "Deterministic", ""), ("Verified against ERA5", "ok") if ver else ("No truth for these dates", "warn"),
             (f"{m['protocol']['dates']} start dates", ""), (f"{m['protocol']['members']} members", ""), (f"{m['protocol']['days']} days", "")]
    chip = "".join(f'<span class="chip {c}">{E(t)}</span>' for t, c in chips)
    hero_cap = ("2 m temperature after 20–30 days minus ERA5: where the model drifts" if ver
                else "Where the start lies outside ERA5's range: what the model has not seen")
    sub = f'{m["checkpoint"]} · {m["ics"]}' + (f' {m["ics_experiment"]} {m["ics_member"]}' if m.get("ics_experiment") else "")
    p1 = (f'<section class="page p1">{band(m, 1, total)}<div class="title"><h1>{E(m["model"])} <i>×</i> {E(m["ics_short"])}</h1>'
          f'<p class="sub">{E(sub)}</p><div class="chips">{chip}</div></div>'
          f'<div class="hero"><figure><img src="fig/{stem}/hero.png" alt="{E(hero_cap)}"><figcaption>{E(hero_cap)}</figcaption></figure>'
          f'<div class="nums">{numbers(m)}</div></div>'
          f'<div class="lower"><div class="short"><h2>{E(T.headline())}.</h2><p>{E(T.fields())} {E(T.ood())} {E(T.shock())}</p>'
          f'<p>{E(T.skill())} {E(T.calib()) if ver else ""}</p><p>{E(T.climate())} {E(T.detail())}</p>'
          f'<p class="how">Every number comes from this test alone and is shown on a fixed scale, the same in every AIUQ '
          f'scorecard. Marks on the scales show the ideal value where there is one.</p></div>'
          f'<div class="about">{about(m, cr)}</div></div>{foot(m, cr)}</section>')
    p2 = (f'<section class="page">{band(m, 2, total)}{section(1, "The start", T.fields() + " " + T.ood())}'
          f'{fig(stem, "fields.png", "Origin of the 45 standard fields of AIUQ-st given to the model.", "Bar of fields by origin", "wide")}'
          f'<div class="g2">{fig(stem, "ood_map.png", "Share of variables and levels outside ERA5 1991–2020 for that day.", "Map of the share of the start outside the ERA5 range")}'
          f'{fig(stem, "ic_strips.png", "Each dot is a grid point: where its value falls in ERA5 range for that day; orange outside.", "Dot strips of initial values against the ERA5 range")}'
          f'{fig(stem, "soil_z.png", "The least usual field of the start, standardised against ERA5.", "Map of standardised soil moisture")}'
          f'{fig(stem, "shock_map.png", "Where the model changes the start most in the first 6 hours.", "Map of the first 6-hour change of T850")}</div>'
          f'{section("", "The first days", T.shock())}{fig(stem, "shock_ts.png", "6-hourly change of global-mean Z500; the shaded band is ±5 m.", "Line chart of 6-hourly change", "wide")}'
          f'{foot(m, cr)}</section>')
    if ver:
        p3 = (f'<section class="page">{band(m, 3, total)}{section(2, "The forecast", T.skill())}'
              f'<div class="g2">{fig(stem, "acc.png", "Anomaly correlation of Z500 against ERA5, with persistence and climatology.", "ACC curve")}'
              f'{fig(stem, "spread_error.png", "Ensemble spread against the error of the ensemble mean, Z500.", "Spread and error curves")}'
              f'{fig(stem, "rmse_map.png", "Where the day-5 error of the ensemble mean is largest.", "Map of Z500 error at day 5")}'
              f'{fig(stem, "ratio_map.png", T.calib(), "Map of spread over error at day 5")}'
              f'{fig(stem, "rank_hist.png", "How often ERA5 falls outside the ensemble, by forecast day. Flat is calibrated.", "Rank histograms")}'
              f'{fig(stem, "reliability.png", "Forecast probability of warm extremes against how often they happened.", "Reliability diagram", "sq")}</div>'
              f'{fig(stem, "spectra.png", T.detail(), "Kinetic energy spectra", "wide sm")}'
              f'{foot(m, cr)}</section>')
    else:
        p3 = (f'<section class="page">{band(m, 3, total)}{section(2, "The forecast", T.skill())}'
              f'<div class="nt"><b>What is not measured here, and why.</b> Useful range, error maps, rank histograms and '
              f'reliability need the weather that actually happened. {E(m["ics_short"])} gives the state of a climate '
              f'simulation, so there is nothing to compare each forecast with. What can be measured is shown instead: '
              f'whether the ensemble spreads as much as ERA5 varies, and how the climate of the forecasts compares with ERA5.</div>'
              + fig(stem, "spread_sat.png", "Ensemble spread of Z500 against ERA5 day-to-day variability: it should level "
                    f"off near the dashed line. At day {m['protocol']['days']} it reaches {m['spread_sat_pct']} % of it.",
                    "Spread growth curve", "wide") +
              f'<div class="g2">{fig(stem, "spectra.png", T.detail(), "Kinetic energy spectra")}'
              f'{fig(stem, "shock_map.png", "Where the model reshapes the start in its first 6 hours.", "Map of the first 6-hour change")}</div>'
              f'{foot(m, cr)}</section>')
    p4 = (f'<section class="page">{band(m, 4, total)}{section(3, "The climate", T.climate())}'
          f'{fig(stem, "drift.png", "2 m temperature minus ERA5 climatology of the same days; bands span the start dates.", "Drift lines", "wide")}'
          f'<div class="g2">{fig(stem, "bias_t2m.png", "2 m temperature after 20–30 days.", "Map of T2m departure")}'
          f'{fig(stem, "bias_tp.png", "Precipitation after 20–30 days.", "Map of precipitation departure")}</div>'
          + f'<div class="sec cr-h"><span>4</span><div><h3>Credits and licences</h3><p>Please cite the model and the data when you use '
          f'these results. Licences apply to the model weights and to the data; outputs derived from them carry the same attribution duties.</p></div></div>'
          f'{credits_table(m, cr)}{foot(m, cr)}</section>')
    return p1 + p2 + p3 + p4


def main(files):
    credits = yaml.safe_load(open(HERE / "credits.yml"))
    css = (HERE / "scorecard.css").read_text(); shell = (HERE / "viewer.html").read_text()
    docs = []
    for f in files:
        stem = pathlib.Path(f).stem; m = json.load(open(f)); d = json.load(open(HERE / "fig" / stem / "derived.json"))
        body = scorecard(stem, m, d, credits)
        (HERE / f"scorecard_{stem}.html").write_text(
            f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{E(m["id"])}</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{css}</style></head>'
            f'<body class="print">{body}</body></html>')
        docs.append((stem, m, body))
    tabs = "".join(f'<button data-c="{i}" aria-pressed="{str(i == 0).lower()}"><b>{E(m["model"])} × {E(m["ics_short"])}</b>'
                   f'<span>{"verified against ERA5" if m["verifiable"] else "climate-model start, no truth"}</span></button>'
                   for i, (_, m, _b) in enumerate(docs))
    cards = "".join(f'<div class="doc" data-c="{i}"{"" if i == 0 else " hidden"}>{b}</div>' for i, (_, _m, b) in enumerate(docs))
    (HERE / "index.html").write_text(shell.replace("{{CSS}}", css).replace("{{TABS}}", tabs).replace("{{DOCS}}", cards))
    print("built", [s for s, *_ in docs])


if __name__ == "__main__":
    main(sys.argv[1:])
