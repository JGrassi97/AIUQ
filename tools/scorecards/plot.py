"""AIUQ scorecard figures in the "Overlap" identity (docs/brand/README.md), drawn directly as SVG.

Maps   : Equal Earth, filled bands split by 0.5 px white lines, ink coastlines 0.4 px, thin Line border, one
         horizontal colour bar naming quantity and unit. Diverging azure -> white -> coral in 11 bands (white on
         zero); sequential "sky" in 9 bands.
Lines  : white ground, Line grid, muted axis text, no top or right frame, every line solid and labelled at its end.
         One model per scorecard: its family colour for what the model produces; ensemble mean 2.5 px ink;
         members 1 px in the model colour at 65 %, ending in a small dot; ranges as 15 % bands.
Text classes (styled by the page CSS): t = tick/value (Figtree, tabular), l = label, b = bold annotation.
"""
import numpy as np
from html import escape as esc
from pyproj import Proj
import cartopy.feature as cf
from contourpy import contour_generator, FillType
from matplotlib.colors import LinearSegmentedColormap, to_hex

# brand tokens
INK = "#14213d"; MUT = "#55627a"; LINE = "#e3e8f0"; MIST = "#f5f8fc"; PAPER = "#ffffff"
AZURE = "#1e9bff"; CORAL = "#ff6b57"; GREEN = "#36c98e"; SUN = "#ffc233"; ACTION = "#1668e3"
CORAL_D = "#c23a28"; REF = "#9aa6b8"; LANDC = "#eef2f7"
MODEL = {"aifs": "#1479f1", "aurora": "#d5523d", "neuralgcm": "#2e9e84", "weathernext": "#fc45c7", "ace": "#c7840d"}
DIV = [to_hex(c) for c in LinearSegmentedColormap.from_list("d", ["#1668e3", "#1e9bff", "#a9d9ff", "#ffffff", "#ffc2b8", "#ff6b57", "#c23a28"], N=11)(np.linspace(0, 1, 11))]
SEQ = [to_hex(c) for c in LinearSegmentedColormap.from_list("s", ["#f2f9ff", "#c5e6ff", "#8fcfff", "#4fb2ff", "#1e9bff", "#1668e3", "#14213d"], N=9)(np.linspace(0, 1, 9))]

EE = Proj(proj="eqearth", R=1); XM, YM = 2.70662, 1.31736
_LONG = np.arange(-180, 180.1, 1.0); _LATG = np.arange(-90, 90.1, 1.0)
_cache = {}; _uid = [0]


def tx(x, y, s, cls="t", a="start", fill=None, extra=""):
    f = f' style="fill:{fill}"' if fill else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{a}"{f}{extra}>{esc(str(s))}</text>'


def _land(k, cx, cy):
    key = round(k, 3)
    if key not in _cache:
        out = []
        for g in cf.LAND.with_scale("110m").geometries():
            for p in getattr(g, "geoms", [g]):
                xy = np.asarray(p.exterior.coords)
                x, y = EE(np.clip(xy[:, 0], -179.999, 179.999), np.clip(xy[:, 1], -89.999, 89.999))
                out.append("M" + "L".join(f"{cx + a * k:.1f},{cy - b * k:.1f}" for a, b in zip(x, y)) + "Z")
        _cache[key] = "".join(out)
    return _cache[key]


def cmap(f, W, edges, title, kind="div", center=0.0, flip=False, regions=None, unit="", fmt="{:+.1f}", lfmt="{:g}",
         land_only=False, ends=("", "")):
    """Filled-band map. div: edges = 5 positive offsets from center (11 bands, white band on center).
    seq: edges = 8 increasing values (9 bands). flip swaps the two ends of the diverging scale (wet = azure)."""
    k = (W - 2) / (2 * XM); cx = W / 2; mh = 2 * YM * k; cy = 1 + mh / 2; H = mh + 52
    o = [f'<svg viewBox="0 0 {W} {H:.0f}" class="fx" role="img" aria-label="{esc(title)}">']
    la = np.linspace(-89.999, 89.999, 60)
    bx, by = EE(np.r_[np.full(60, 179.999), np.full(60, -179.999)], np.r_[la, la[::-1]])
    outline = "M" + "L".join(f"{cx + a * k:.1f},{cy - b * k:.1f}" for a, b in zip(bx, by)) + "Z"; land = _land(k, cx, cy)
    o.append(f'<path d="{outline}" fill="{PAPER}"/>' + (f'<path d="{land}" fill="{LANDC}"/>' if land_only else ""))
    z = np.where(np.isfinite(f), f, center if kind == "div" else -1e9)
    cg = contour_generator(x=_LONG, y=_LATG, z=z, fill_type=FillType.OuterCode)
    if kind == "div":
        b = [center + e for e in edges]; bnd = [-1e12] + [2 * center - e for e in b[::-1]] + b + [1e12]
        cols = DIV[::-1] if flip else DIV
    else:
        bnd = [-1e12] + list(edges) + [1e12]; cols = SEQ
    _uid[0] += 1; cid = f"c{_uid[0]}"
    if land_only: o.append(f'<clipPath id="{cid}"><path d="{land}"/></clipPath><g clip-path="url(#{cid})">')
    for i in range(len(cols)):
        if cols[i] == "#ffffff": continue
        pts, codes = cg.filled(bnd[i], bnd[i + 1]); d = []
        for P_, C in zip(pts, codes):
            x, y = EE(np.clip(P_[:, 0], -179.999, 179.999), np.clip(P_[:, 1], -89.999, 89.999)); X, Y = cx + x * k, cy - y * k
            st = list(np.flatnonzero(C == 1)) + [len(C)]
            for a, b_ in zip(st[:-1], st[1:]): d.append("M" + "L".join(f"{p:.1f},{q:.1f}" for p, q in zip(X[a:b_], Y[a:b_])) + "Z")
        if d: o.append(f'<path d="{"".join(d)}" fill="{cols[i]}" fill-rule="evenodd" stroke="#fff" stroke-width=".5"/>')
    if land_only: o.append("</g>")
    o.append(f'<path d="{land}" fill="none" stroke="{INK}" stroke-width=".4"/><path d="{outline}" fill="none" stroke="{LINE}" stroke-width="1"/>')
    sc = max(0.8, W / 706) * 1.25
    for name, val, (lo, la_), off in regions or []:
        ax, ay = EE(lo, la_); ax, ay = cx + ax * k, cy - ay * k
        w = max(len(name) * 5.6, 44) + 16; lx = min(max(ax + off[0] * sc, w / 2 + 2), W - w / 2 - 2); ly = min(max(ay - off[1] * sc, 16), mh - 16)
        o.append(f'<path d="M{ax:.1f},{ay:.1f}L{lx:.1f},{ly:.1f}" stroke="{INK}" stroke-width=".9"/>'
                 f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="2.6" fill="{PAPER}" stroke="{INK}" stroke-width="1.3"/>'
                 f'<rect x="{lx - w / 2:.1f}" y="{ly - 13:.1f}" width="{w:.1f}" height="26" rx="13" fill="{INK}"/>'
                 + tx(lx, ly - 2.5, name, "b", "middle", "#fff") + tx(lx, ly + 8.5, f"{fmt.format(val)} {unit}", "t", "middle", "#a9d9ff"))
    # one horizontal colour bar, ticks at the band edges, quantity and unit underneath
    bw = min(W * 0.78, 470); x0 = (W - bw) / 2; y0 = mh + 8; n = len(cols); sw = bw / n
    for i, c in enumerate(cols):
        o.append(f'<rect x="{x0 + i * sw:.2f}" y="{y0}" width="{sw + 0.3:.2f}" height="8" fill="{c}"/>')
    o.append(f'<rect x="{x0:.1f}" y="{y0}" width="{bw:.1f}" height="8" fill="none" stroke="{LINE}" stroke-width=".8"/>')
    for i, e in enumerate(bnd[1:-1]):
        xx = x0 + (i + 1) * sw; o.append(tx(xx, y0 + 18, lfmt.format(e), "t", "middle"))
    if ends[0]: o.append(tx(x0 - 6, y0 + 7.5, ends[0], "t", "end"))
    if ends[1]: o.append(tx(x0 + bw + 6, y0 + 7.5, ends[1], "t"))
    o.append(tx(W / 2, y0 + 34, title, "l", "middle"))
    return "".join(o) + "</svg>"


class Chart:
    def __init__(s, W, H, xd, yd, m=(32, 70, 18, 30), xlog=False):
        s.W, s.H, s.xd, s.yd, s.xlog = W, H, xd, yd, xlog; s.l, s.r, s.t, s.b = m; s.o = []; s.ends = []

    def X(s, v):
        a, b = s.xd; f = np.log(np.asarray(v, float) / a) / np.log(b / a) if s.xlog else (np.asarray(v, float) - a) / (b - a)
        return s.l + f * (s.W - s.l - s.r)

    def Y(s, v):
        a, b = s.yd; return s.H - s.b - (np.asarray(v, float) - a) / (b - a) * (s.H - s.t - s.b)

    def axes(s, xt, yt, xl="", yl="", xf="{:g}", yf="{:g}", xlab=None):
        for v in yt:
            y = s.Y(v); s.o.append(f'<path d="M{s.l},{y:.1f}H{s.W - s.r}" stroke="{LINE}" stroke-width=".8"/>' + tx(s.l - 6, y + 3, yf.format(v), "t", "end"))
        yb = s.H - s.b; s.o.append(f'<path d="M{s.l},{yb}H{s.W - s.r}" stroke="{MUT}" stroke-width=".8"/>')
        for i, v in enumerate(xt):
            x = s.X(v); s.o.append(f'<path d="M{x:.1f},{yb}v4" stroke="{MUT}" stroke-width=".8"/>' + tx(x, yb + 14, xlab[i] if xlab else xf.format(v), "t", "middle"))
        if yl: s.o.append(tx(0, 9, yl, "l"))
        if xl: s.o.append(tx(s.W - s.r, s.H - 1, xl, "t", "end"))
        return s

    def line(s, xs, ys, c=INK, w=2, op=1, end=None):
        d = "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in zip(s.X(xs), s.Y(ys)))
        s.o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" opacity="{op}"/>')
        if end: s.ends.append((float(s.X(xs[-1])), float(s.Y(ys[-1])), end, c))
        return s

    def band(s, xs, lo, hi, c, op=0.15):
        X = s.X(xs); d = "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in zip(np.r_[X, X[::-1]], np.r_[s.Y(hi), s.Y(lo)[::-1]]))
        s.o.append(f'<path d="{d}Z" fill="{c}" opacity="{op}"/>'); return s

    def rect(s, x0, x1, y0, y1, c, op=1):
        X0, X1, Y0, Y1 = float(s.X(x0)), float(s.X(x1)), float(s.Y(y1)), float(s.Y(y0))
        s.o.append(f'<rect x="{X0:.1f}" y="{Y0:.1f}" width="{X1 - X0:.1f}" height="{Y1 - Y0:.1f}" fill="{c}" opacity="{op}"/>'); return s

    def hline(s, y, c=INK, w=1, lab=None):
        yy = float(s.Y(y)); s.o.append(f'<path d="M{s.l},{yy:.1f}H{s.W - s.r}" stroke="{c}" stroke-width="{w}"/>')
        if lab: s.ends.append((s.W - s.r, yy, lab, c))
        return s

    def vline(s, x, c=INK, w=1):
        s.o.append(f'<path d="M{float(s.X(x)):.1f},{s.t}V{s.H - s.b}" stroke="{c}" stroke-width="{w}"/>'); return s

    def dot(s, x, y, c=INK, r=3.4, fill=PAPER):
        s.o.append(f'<circle cx="{float(s.X(x)):.1f}" cy="{float(s.Y(y)):.1f}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="1.8"/>'); return s

    def txt(s, x, y, t, c=INK, cls="b", a="start", dx=0, dy=0):
        s.o.append(tx(float(s.X(x)) + dx, float(s.Y(y)) + dy, t, cls, a, c)); return s

    def svg(s, label=""):
        ly = -99
        for x, y, lab, c in sorted(s.ends, key=lambda e: e[1]):
            y = max(y, ly + 12); ly = y; s.o.append(tx(x + 7, y + 3.5, lab, "b", fill=c))
        return f'<svg viewBox="0 0 {s.W} {s.H}" class="fx" role="img" aria-label="{esc(label)}">' + "".join(s.o) + "</svg>"


def plume(m, rng, col, W=330, H=124):
    """Members opening from one start (1 px, model colour, 65 %, small end dot); ensemble mean 2.5 px ink."""
    D = m["protocol"]["days"]; nm = m["protocol"]["members"] if m["ensemble"] else 1
    t = np.linspace(0, D, 90); g = 1 - np.exp(-t / 4.2); x = 10 + t / D * (W - 30); yc = 52; amp = 34
    o = [f'<svg viewBox="0 0 {W} {H}" class="fx" role="img" aria-label="{nm} ensemble members spreading over {D} days">']
    a = np.sort(rng.standard_normal(nm)) if nm > 1 else np.zeros(1); a = a / (np.abs(a).max() or 1); ys = []
    if m.get("useful_days"):
        xu = 10 + m["useful_days"]["Z500"] / D * (W - 30)
        o.append(f'<path d="M{xu:.1f},14V{H - 22}" stroke="{LINE}" stroke-width="1"/>' + tx(xu + 5, 12, f"useful to day {m['useful_days']['Z500']:.1f}", "t"))
    for i in range(nm):
        w = np.convolve(rng.standard_normal(len(t) + 20), np.ones(21) / 21, "valid")[:len(t)] * 2.2
        yy = yc - amp * g * (1.0 * a[i] + 0.16 * w); ys.append(yy)
        o.append('<path d="M' + "L".join(f"{p:.1f},{q:.1f}" for p, q in zip(x, yy)) + f'" fill="none" stroke="{col}" stroke-width="1" opacity=".65"/>'
                 f'<circle cx="{x[-1]:.1f}" cy="{yy[-1]:.1f}" r="1.6" fill="{col}"/>')
    mn = np.mean(ys, axis=0); o.append('<path d="M' + "L".join(f"{p:.1f},{q:.1f}" for p, q in zip(x, mn)) + f'" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>')
    o.append(f'<circle cx="{x[0]:.1f}" cy="{yc}" r="4" fill="{INK}"/>')
    yb = H - 18; o.append(f'<path d="M{x[0]:.1f},{yb}H{x[-1]:.1f}" stroke="{MUT}" stroke-width=".8"/>')
    for d in range(0, D + 1, 10):
        xx = 10 + d / D * (W - 30); o.append(f'<path d="M{xx:.1f},{yb}v4" stroke="{MUT}" stroke-width=".8"/>' + tx(xx, yb + 14, f"day {d}" if d == D else d, "t", "middle"))
    return "".join(o) + "</svg>"


def ruler(v, lo, hi, ideal=None, W=160):
    """Fixed scale of a headline number: coral pointer at the value, ink tick at the ideal value."""
    X = lambda q: 5 + (q - lo) / (hi - lo) * (W - 10); o = [f'<svg viewBox="0 0 {W} 30" class="fx" role="img" aria-label="fixed scale {lo:g} to {hi:g}">']
    o.append(f'<rect x="5" y="11" width="{W - 10}" height="6" rx="3" fill="{MIST}" stroke="{LINE}" stroke-width=".8"/>')
    if v is not None:
        if ideal is not None: o.append(f'<path d="M{X(ideal):.1f},7V21" stroke="{INK}" stroke-width="2" stroke-linecap="round"/>')
        p = X(min(max(v, lo), hi)); o.append(f'<circle cx="{p:.1f}" cy="14" r="5.5" fill="{CORAL}" stroke="#fff" stroke-width="2"/>')
    o.append(tx(5, 30, f"{lo:g}", "t") + tx(W - 5, 30, f"{hi:g}", "t", "end"))
    return "".join(o) + "</svg>"


def locator(d0, d1, D=30, W=150):
    """Where a section sits on the forecast: days d0-d1 of D."""
    X = lambda q: 4 + q / D * (W - 8); o = [f'<svg viewBox="0 0 {W} 24" class="fx loc" role="img" aria-label="forecast days {d0} to {d1}">']
    o.append(f'<rect x="4" y="5" width="{W - 8}" height="6" rx="3" fill="{MIST}" stroke="{LINE}" stroke-width=".8"/>')
    o.append(f'<rect x="{X(d0) - 3:.1f}" y="5" width="{X(d1) - X(d0) + 6:.1f}" height="6" rx="3" fill="{AZURE}"/>')
    for d in range(0, D + 1, 10): o.append(tx(X(d), 22, f"day {d}" if d == 0 else d, "t", "middle"))
    return "".join(o) + "</svg>"
