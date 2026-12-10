"""Figures of one scorecard, from that scorecard's metrics file only.

STAND-IN DATA: the maps are synthetic fields scaled to the metrics (seeded by the file name), in place of the
fields the HPC extraction will provide. Their style, scales and region callouts are the real design.

python figures.py metrics/<stem>.json  ->  fig/<stem>/*.png and fig/<stem>/derived.json
"""
import json, sys, pathlib, zlib
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.crs as ccrs, cartopy.feature as cf
import shapely
from shapely.ops import unary_union
from scipy.ndimage import gaussian_filter

HERE = pathlib.Path(__file__).parent
NAVY = "#101f37"; INK = "#172b46"; MUTED = "#53657a"; SOFT = "#7d8da0"; TEAL = "#087f78"; TEAL_L = "#78e4d4"
ORANGE = "#eb6834"; LINE = "#e3e9ee"; PALE = "#f1f5f8"; OCEAN = "#f4f7f9"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.labelcolor": MUTED, "axes.labelsize": 8, "axes.edgecolor": "#c9d4dd", "axes.linewidth": 0.7,
    "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.frameon": False, "legend.fontsize": 7.8,
    "savefig.dpi": 200, "savefig.facecolor": "white", "lines.linewidth": 1.6, "lines.solid_capstyle": "round"})

lon = np.arange(-180, 180.1, 1.0); lat = np.arange(-90, 90.1, 1.0); LON, LAT = np.meshgrid(lon, lat)
W = np.cos(np.deg2rad(LAT)); PC = ccrs.PlateCarree(); ROB = ccrs.Robinson()
_land = unary_union(list(cf.LAND.with_scale("110m").geometries()))
LAND = shapely.contains_xy(_land, LON, LAT).astype(float); LANDs = gaussian_filter(LAND, 1.5)
def sig(x, s=5): return 1 / (1 + np.exp(-x / s))
POLAR = sig(np.abs(LAT) - 52)

# Named boxes used to describe where a map is largest: (lon0, lon1, lat0, lat1, label offset in points)
REGIONS = {"Siberia": (60, 140, 50, 72, (34, -26)), "northern Canada": (-130, -60, 52, 72, (-40, -26)),
    "Greenland": (-55, -20, 62, 83, (-48, -6)), "Antarctica": (-180, 180, -90, -66, (-70, 26)),
    "the Arctic Ocean": (-180, 180, 78, 90, (60, -16)), "the Southern Ocean": (-180, 180, -64, -48, (40, -20)),
    "the Amazon": (-75, -45, -15, 5, (-40, -16)), "the Congo basin": (10, 30, -8, 5, (24, -18)),
    "the Sahara": (-15, 35, 15, 32, (-30, 18)), "Europe": (-10, 40, 38, 68, (-26, 20)),
    "the North Atlantic": (-60, -10, 30, 60, (-30, -14)), "the North Pacific": (150, 180, 30, 60, (30, -12)),
    "the Tibetan Plateau": (75, 100, 28, 40, (30, -18)), "Australia": (115, 153, -38, -12, (24, -16)),
    "the Maritime Continent": (95, 150, -10, 10, (30, 14)), "the tropical Pacific": (-170, -100, -10, 10, (0, 16))}


def gmean(f): return float(np.nansum(f * W) / np.nansum(W * np.isfinite(f)))


def rank_regions(f, k=3, absval=True):
    out = []
    for name, (a, b, c, d, off) in REGIONS.items():
        msk = (LON >= a) & (LON <= b) & (LAT >= c) & (LAT <= d) & np.isfinite(f)
        if msk.sum() < 10: continue
        v = float(np.sum(f[msk] * W[msk]) / np.sum(W[msk]))
        out.append((abs(v) if absval else v, v, name, ((a + b) / 2, (c + d) / 2), off))
    out.sort(reverse=True)
    return [(n, v, c, o) for _, v, n, c, o in out[:k]]


class Fields:
    """Synthetic stand-in for the extracted fields, consistent with the metrics."""
    def __init__(self, m, stem):
        self.r = np.random.default_rng(zlib.crc32(stem.encode()))
        self.m = m

    def noise(self, s=5):
        f = gaussian_filter(self.r.standard_normal(LON.shape), [s, s], mode=["nearest", "wrap"]); return f / f.std()

    def scaled(self, f, target):  # shift so the area-weighted mean equals target
        return f + (target - gmean(f))

    def ood(self):
        f = np.clip(1 + 6 * LANDs * POLAR + 9 * np.exp(-((LAT + 70) / 8) ** 2) + 4 * np.exp(-((LAT - 78) / 7) ** 2)
                    + 0.7 * self.noise(6), 0, None)
        return np.clip(f * self.m["ood_pct"] / gmean(f), 0, None)

    def soil_z(self):
        k = 1.0 if self.m["ood_pct"] > 2 else 0.25
        f = 1.6 * self.noise(4) * k + 0.9 * k
        return np.where(LANDs > 0.35, f, np.nan)

    def shock(self):
        k = self.m["shock_m"] / 9
        return (0.2 * self.noise(3) + k * (1.6 * LANDs * POLAR * self.noise(2) + 1.3 * np.exp(-((LAT + 72) / 6) ** 2)))

    def bias_t2m(self):
        f = (1.7 * LANDs * POLAR * (0.8 + 0.5 * self.noise(4)) + 0.35 * self.noise(5)
             - 0.6 * np.exp(-(LAT / 12) ** 2) * LANDs + 2.0 * np.exp(-((LAT + 78) / 7) ** 2))
        return self.scaled(f, self.m["drift"]["global"])

    def bias_tp(self):
        return (1.5 * np.exp(-((LAT - 6) / 7) ** 2) * (1 - LAND) - 1.4 * np.exp(-((LAT - 3) / 9) ** 2) * LANDs
                + 0.4 * self.noise(3) * np.exp(-(LAT / 30) ** 2))

    def rmse(self):
        g = self.m.get("rmse_z500_d5", 38)
        f = np.clip(20 + 45 * np.exp(-((np.abs(LAT) - 55) / 15) ** 2) + 10 * self.noise(5) * np.exp(-((np.abs(LAT) - 55) / 20) ** 2)
                    - 8 * np.exp(-(LAT / 15) ** 2), 3, None)
        return f * g / gmean(f)

    def ratio(self):
        f = 0.15 * self.noise(5) - 0.25 * np.exp(-(LAT / 14) ** 2) + 0.08 * np.exp(-((np.abs(LAT) - 50) / 12) ** 2)
        return np.clip(f - gmean(f) + self.m["spread_error"]["Z500"], 0.4, 1.5)


def map_axes(fig, rect=None):
    ax = fig.add_axes(rect, projection=ROB) if rect else fig.add_subplot(projection=ROB)
    ax.set_global(); ax.spines["geo"].set_edgecolor("#c9d4dd"); ax.spines["geo"].set_linewidth(0.6)
    ax.add_feature(cf.OCEAN.with_scale("110m"), facecolor=OCEAN, zorder=0)
    ax.gridlines(color="#d9e1e8", linewidth=0.35, xlocs=range(-180, 181, 60), ylocs=range(-60, 61, 30))
    return ax


def draw_map(ax, f, levels, cmap, extend="both"):
    lv = np.round(levels, 6); ncol = len(lv) - 1 + (extend in ("both", "min")) + (extend in ("both", "max"))
    cm = plt.get_cmap(cmap, ncol); nrm = BoundaryNorm(lv, ncol, extend=extend)
    from scipy.ndimage import zoom
    fin = np.isfinite(f); ff = zoom(np.where(fin, f, np.nanmean(f)), 4, order=1)
    ff[zoom(fin.astype(float), 4, order=1) < 0.5] = np.nan
    lo_, la_ = np.linspace(-180, 180, ff.shape[1]), np.linspace(-90, 90, ff.shape[0])
    cs = ax.pcolormesh(lo_, la_, ff, cmap=cm, norm=nrm, transform=PC, zorder=1, shading="nearest", rasterized=True)
    ax.coastlines(lw=0.45, color="#2c3b4d", zorder=3)
    return cs


def cbar(fig, cs, cax, label):
    c = fig.colorbar(cs, cax=cax, orientation="horizontal"); c.outline.set_visible(False)
    c.ax.tick_params(labelsize=7.5, length=0, colors=MUTED); c.set_label(label, color=MUTED, fontsize=8, labelpad=4)


def callouts(ax, regions, unit, fmt="{:+.1f}"):
    tr = PC._as_mpl_transform(ax)
    for name, v, (x, y), off in regions:
        ax.annotate(f"{name}\n{fmt.format(v)} {unit}", xy=(x, y), xycoords=tr, xytext=off, textcoords="offset points",
                    ha="center", va="center", fontsize=7.6, color=NAVY, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c9d4dd", lw=0.6),
                    arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.7, shrinkA=0, shrinkB=2))
        ax.plot(x, y, "o", ms=3.2, color=NAVY, transform=PC, zorder=6)


def single_map(path, f, levels, cmap, label, regions=None, unit="", fmt="{:+.1f}", extend="both", size=(6.4, 3.75)):
    fig = plt.figure(figsize=size)
    ax = map_axes(fig); cs = draw_map(ax, f, levels, cmap, extend)
    if regions: callouts(ax, regions, unit, fmt)
    c = fig.colorbar(cs, ax=ax, orientation="horizontal", extend=extend, spacing="uniform", shrink=0.62, aspect=45, pad=0.03); c.outline.set_visible(False)
    c.ax.tick_params(labelsize=7.5, length=0, colors=MUTED); c.set_label(label, color=MUTED, fontsize=8, labelpad=4)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06); plt.close(fig)


def make(path_json):
    m = json.load(open(path_json)); stem = pathlib.Path(path_json).stem
    out = HERE / "fig" / stem; out.mkdir(parents=True, exist_ok=True)
    F = Fields(m, stem); d = {}
    ver = m["verifiable"]; D = m["protocol"]["days"]

    ood = F.ood(); r_ood = rank_regions(ood); d["ood_regions"] = [n for n, *_ in r_ood]
    bt = F.bias_t2m(); r_bt = rank_regions(bt); d["bias_regions"] = [(n, round(v, 1)) for n, v, *_ in r_bt]
    # hero: verifiable -> 2 m temperature after 20-30 days; climate-model ICs -> where the start is unusual
    if ver:
        single_map(out / "hero.png", bt, np.arange(-3, 3.01, 0.5), "RdBu_r",
                   "2 m temperature, forecast days 20–30, minus ERA5 (K)", r_bt, "K", size=(7.2, 4.1))
    else:
        single_map(out / "hero.png", ood, np.arange(0, 16.1, 2), "YlOrBr",
                   "Share of variables × levels outside the ERA5 1991–2020 range at the start (%)", r_ood, "%",
                   fmt="{:.0f}", extend="max", size=(7.2, 4.1))

    single_map(out / "ood_map.png", ood, np.arange(0, 16.1, 2), "YlOrBr",
               "Variables × levels outside the ERA5 1991–2020 range for that day (%)", r_ood[:2], "%", "{:.0f}", "max")
    single_map(out / "soil_z.png", F.soil_z(), np.arange(-4, 4.1, 0.5), "BrBG",
               "Top-layer soil moisture, standardised against ERA5 for that day (σ)")
    sh = F.shock(); single_map(out / "shock_map.png", sh, np.arange(-2, 2.01, 0.25), "RdBu_r",
                               "T850 change in the first 6 h, minus ERA5's change over the same hours (K)" if ver
                               else "T850 change in the first 6 h, minus the mean 6-h change of ERA5 for that month (K)")
    single_map(out / "bias_t2m.png", bt, np.arange(-3, 3.01, 0.5), "RdBu_r",
               "2 m temperature, days 20–30, minus ERA5 climatology of the same days (K)", r_bt[:2], "K")
    single_map(out / "bias_tp.png", F.bias_tp(), np.arange(-2.5, 2.51, 0.5), "BrBG",
               "Precipitation, days 20–30, minus ERA5 climatology of the same days (mm/day)")
    if ver:
        rm = F.rmse(); r_rm = rank_regions(rm, 2)
        single_map(out / "rmse_map.png", rm, np.arange(0, 101, 10), "Purples", "Z500 error of the ensemble mean at day 5 (m)",
                   r_rm, "m", "{:.0f}", "max")
        ra = F.ratio(); r_ra = rank_regions(ra - 1, 2); d["ratio_regions"] = [(n, round(v + 1, 2)) for n, v, *_ in r_ra]
        single_map(out / "ratio_map.png", ra, np.arange(0.5, 1.51, 0.1), "PuOr",
                   "Spread / error of Z500 at day 5   ·   below 1 overconfident, above 1 underconfident")

    # fields of this start, by origin
    f = m["fields"]; fig, ax = plt.subplots(figsize=(6.4, 0.62))
    parts = [(f["source"], "from " + m["ics_short"], TEAL), (f["static"], "static support file", "#8fa4b6"),
             (f["climatology"], "ERA5 climatology", ORANGE)]
    x = 0
    for v, lab, c in parts:
        if v == 0: continue
        ax.barh(0, v, left=x, color=c, height=0.7); ax.text(x + v / 2, 0, f"{v}", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        x += v
    lx = 0
    for v, lab, c in parts:
        if v == 0: continue
        ax.add_patch(plt.Rectangle((lx, -0.78), 0.9, 0.22, color=c, lw=0, clip_on=False))
        t = ax.text(lx + 1.3, -0.67, f"{lab} ({v})", va="center", fontsize=7.8, color=MUTED)
        lx += 1.3 + 0.62 * len(t.get_text()) + 2.5
    ax.set_xlim(0, f["total"]); ax.set_ylim(-1.0, 0.4); ax.axis("off")
    fig.savefig(out / "fields.png", bbox_inches="tight"); plt.close(fig)

    # where the start falls in ERA5's range, by variable
    rng = F.r; vars_ = ["T850", "Z500", "Q850", "SST", "Soil moisture", "Snow depth", "Sea ice"]
    k = min(1.0, m["ood_pct"] / 6)
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for i, v in enumerate(vars_):
        ax.add_patch(plt.Rectangle((-1, i - 0.32), 2, 0.64, color="#e8eef2", lw=0))
        sh_ = {"Soil moisture": 0.9, "Snow depth": 0.6, "Sea ice": 0.5}.get(v, 0.1) * k
        w = {"Soil moisture": 1.4, "Snow depth": 1.6}.get(v, 0.9) * (0.5 + 0.5 * k)
        xs = rng.normal(sh_, w * 0.45, 500); ins = np.abs(xs) <= 1
        ax.scatter(xs[ins], i + rng.uniform(-0.24, 0.24, ins.sum()), s=2.2, color=TEAL, alpha=0.45, lw=0)
        ax.scatter(xs[~ins], i + rng.uniform(-0.24, 0.24, (~ins).sum()), s=3.5, color=ORANGE, alpha=0.9, lw=0)
        p = 100 * (~ins).mean(); ax.text(2.8, i, f"{p:.0f} %", va="center", ha="right", fontsize=8, color=ORANGE if p >= 5 else MUTED, fontweight="bold")
    ax.set_yticks(range(len(vars_))); ax.set_yticklabels(vars_); ax.set_xlim(-2.6, 2.85); ax.invert_yaxis(); ax.grid(False)
    ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["ERA5 min", "median", "ERA5 max"]); ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    fig.savefig(out / "ic_strips.png", bbox_inches="tight"); plt.close(fig)

    # first days: 6-hourly change of global-mean Z500
    t = np.arange(0.25, 5.01, 0.25); s = m["shock_m"]
    fc = np.r_[s, -0.66 * s, 0.45 * s, -0.28 * s, 0.18 * s, -0.1 * s, 0.06 * s, rng.normal(0, 0.45, len(t) - 7)] if s > 3 else rng.normal(0, 0.45, len(t)) + np.r_[s, np.zeros(len(t) - 1)]
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    ax.axhspan(-5, 5, color=PALE, zorder=0, lw=0); ax.text(4.95, 4.3, "±5 m", ha="right", fontsize=7.5, color=SOFT)
    ax.plot(t, rng.normal(0, 0.5, len(t)), color=SOFT, lw=1.2, label="ERA5" if ver else "ERA5, same month (typical)")
    ax.plot(t, fc, color=ORANGE, lw=2.1, marker="o", ms=3, label="ensemble mean")
    ax.set_xlabel("forecast day"); ax.set_ylabel("m per 6 h"); ax.legend(loc="lower right", ncol=2)
    ax.set_ylim(min(-6, fc.min() - 1), max(6, fc.max() + 1))
    fig.savefig(out / "shock_ts.png", bbox_inches="tight"); plt.close(fig)

    L = np.arange(0, 15.01, 0.1)
    if ver:
        u = m["useful_days"]["Z500"]; k0 = u - 0.98
        acc = 1 / (1 + np.exp((L - k0) / 1.7)) ** 0.5
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        ax.plot(L, np.exp(-L / 2.2), color=SOFT, ls="--", lw=1.2, label="persistence")
        ax.plot(L, np.full_like(L, 0.0), color="#b7c4cf", lw=1.0, label="climatology")
        ax.plot(L, acc, color=TEAL, lw=2.4, label="ensemble mean")
        ax.axhline(0.6, color=ORANGE, lw=0.9); ax.plot([u], [0.6], "o", color=TEAL, ms=6, zorder=5)
        ax.annotate(f"useful up to day {u:.1f}", (u, 0.6), (u + 1.2, 0.85), color=TEAL, fontsize=8.5, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
        ax.set_ylim(-0.05, 1.03); ax.set_xlabel("forecast day"); ax.set_ylabel("anomaly correlation, Z500"); ax.legend(loc="lower left")
        fig.savefig(out / "acc.png", bbox_inches="tight"); plt.close(fig)

        r5 = m["spread_error"]["Z500"]; e = 10 + 70 * (1 - np.exp(-L / 6)); sp = e * np.clip(r5 - 0.1 + 0.15 * L / 15, 0, 1.05)
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        ax.fill_between(L, sp, e, where=e > sp, color=ORANGE, alpha=0.15, lw=0, label="spread missing")
        ax.plot(L, e, color=NAVY, lw=2.2, label="error of the ensemble mean"); ax.plot(L, sp, color=TEAL, lw=2.2, label="ensemble spread")
        ax.set_xlabel("forecast day"); ax.set_ylabel("Z500 (m)"); ax.legend(loc="lower right")
        fig.savefig(out / "spread_error.png", bbox_inches="tight"); plt.close(fig)

        fig, axs = plt.subplots(1, 3, figsize=(5.0, 2.3), sharey=True); n = m["protocol"]["members"]
        for ax, (dd, c) in zip(axs, [(3, 0.9), (7, 0.35), (14, 0.06)]):
            r = np.arange(n + 1); h = 1 + c * ((r - n / 2) / (n / 2)) ** 2 + 0.05 * rng.standard_normal(n + 1); h /= h.sum()
            ax.bar(r, h, color=TEAL, width=0.78); ax.axhline(1 / (n + 1), color=ORANGE, lw=1.1)
            ax.set_title(f"Day {dd}"); ax.set_xticks([0, n // 2, n]); ax.grid(axis="x", visible=False)
        axs[0].set_ylabel("frequency"); fig.supxlabel("rank of ERA5 among the members (T850)", fontsize=7.8, color=MUTED, y=-0.04)
        fig.savefig(out / "rank_hist.png", bbox_inches="tight"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(3.0, 2.9)); p = np.linspace(0.05, 0.95, 10); o = 0.5 + (p - 0.5) * 0.8 + 0.02
        ax.plot([0, 1], [0, 1], color=SOFT, lw=0.9); ax.plot(p, o, "o-", color=TEAL, lw=2, ms=4)
        ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency"); ax.set_aspect("equal")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title("T2m above its 90th percentile, day 7", fontsize=8)
        fig.savefig(out / "reliability.png", bbox_inches="tight"); plt.close(fig)
    else:
        L = np.arange(0, D + 0.01, 0.1); sat = m["spread_sat_pct"] / 100; s2 = 72 * sat * (1 - np.exp(-L / 4.2)) + 6 * np.exp(-L / 0.7)
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        ax.axhline(72, color=SOFT, ls="--", lw=1.1); ax.text(0.2, 74.5, "ERA5 day-to-day variability, same months", fontsize=7.8, color=MUTED)
        ax.plot(L, s2, color=ORANGE, lw=2.3, label="ensemble spread"); ax.set_ylim(0, 85)
        ax.set_xlabel("forecast day"); ax.set_ylabel("Z500 (m), NH extratropics"); ax.legend(loc="lower right")
        fig.savefig(out / "spread_sat.png", bbox_inches="tight"); plt.close(fig)

    # climate: drift and spectra
    dd = np.arange(0, D + 1)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for lab, c in [("NH extratropics", ORANGE), ("global", NAVY), ("tropics", TEAL)]:
        end = m["drift"][lab]; mm = end * (1 - np.exp(-dd / 9)) / (1 - np.exp(-D / 9)); sdev = 0.05 + 0.12 * np.sqrt(dd / D)
        ax.fill_between(dd, mm - sdev, mm + sdev, color=c, alpha=0.1, lw=0); ax.plot(dd, mm, color=c, lw=2)
        ax.text(D + 0.6, end, f"{lab}  {end:+.2f} K", color=c, va="center", fontsize=8, fontweight="bold")
    ax.axhline(0, color=SOFT, lw=0.8); ax.set_xlim(0, D * 1.38); ax.set_xticks(range(0, D + 1, 5))
    ax.set_xlabel("forecast day"); ax.set_ylabel("T2m minus ERA5 climatology (K)")
    fig.savefig(out / "drift.png", bbox_inches="tight"); plt.close(fig)

    kk = np.arange(2, 300); ref = kk ** -3.0 * 1e4; ref[kk < 12] = kk[kk < 12] ** -1.0 * 1e4 * 12 ** -2
    er = m["eff_res_km"]; kc = 20000 / er
    fig, ax = plt.subplots(figsize=(6.4, 2.6)); ax.loglog(kk, ref, color=NAVY, lw=2.2, label="ERA5")
    for dday, c in [(1, TEAL_L), (5, TEAL), (10, "#04524d")]:
        ax.loglog(kk, ref * np.exp(-(kk / (kc * (1.9 - 0.09 * dday))) ** 2.2), color=c, lw=1.6, label=f"day {dday}")
    ax.axvline(kc, color=ORANGE, lw=0.9); ax.text(kc * 1.05, ref[3], f"effective resolution\n≈ {er} km", color=ORANGE, fontsize=8)
    ax.set_xlabel("total wavenumber"); ax.set_ylabel("kinetic energy, 250 hPa"); ax.legend(loc="lower left", ncol=4)
    fig.savefig(out / "spectra.png", bbox_inches="tight"); plt.close(fig)

    (out / "derived.json").write_text(json.dumps(d, indent=1))
    print(stem, "ok")


if __name__ == "__main__":
    for p in sys.argv[1:]: make(p)
