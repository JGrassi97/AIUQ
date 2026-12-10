"""Draw the README and documentation figures in the AIUQ style (docs/brand/README.md).

    uv run --with numpy --with matplotlib --with cartopy python readme_figures.py readme.npz [--font-dir DIR]

readme.npz comes from extract_readme_data.py. Writes, next to this script, a light and a dark version of
forecast_maps, ensemble_plume and ensemble_spread. --font-dir: a folder with the Figtree .ttf files; without
it Matplotlib's sans-serif is used.
"""

import argparse
import glob
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Brand values: docs/brand/README.md. Maps keep dark lines in both themes: the map itself is light.
DIVERGING = ["#1668e3", "#1e9bff", "#a9d9ff", "#ffffff", "#ffc2b8", "#ff6b57", "#c23a28"]
SEQUENTIAL = ["#f2f9ff", "#c5e6ff", "#8fcfff", "#4fb2ff", "#1e9bff", "#1668e3", "#14213d"]
THEMES = {
    "light": dict(bg="#ffffff", ink="#14213d", muted="#55627a", line="#e3e8f0", map_ink="#14213d",
                  models={"aifs": "#1479f1", "aurora": "#d5523d", "neuralgcm": "#2e9e84"}),
    "dark": dict(bg="#14213d", ink="#f5f8ff", muted="#a9b8d4", line="#2c3d63", map_ink="#14213d",
                 models={"aifs": "#4fb2ff", "aurora": "#ff8674", "neuralgcm": "#4fd6a8"}),
}
MODELS = [("aifs", "AIFS ENS 2.0"), ("aurora", "Aurora 1.5 ENS"), ("neuralgcm", "NeuralGCM stochastic 1.4°")]
TURIN = "Turin (45.07° N, 7.69° E)"
WIDTH, DPI = 8.3, 200                       # 1660 px wide, as the previous figures


def setup_fonts(font_dir):
    family = "sans-serif"
    if font_dir:
        for f in glob.glob(os.path.join(font_dir, "Figtree*.ttf")):
            font_manager.fontManager.addfont(f)
            family = "Figtree"
    plt.rcParams.update({"font.family": family, "font.size": 8, "axes.titlesize": 9,
                         "contour.negative_linestyle": "solid"})


def cmap(stops, n):
    return LinearSegmentedColormap.from_list("aiuq", stops, N=n)


def style(fig, th):
    fig.patch.set_facecolor(th["bg"])


def title(ax, th, key, name):
    """Model name in ink, after a small disc in the model colour."""
    ax.set_title("")
    ax.plot([0.012], [1.075], "o", transform=ax.transAxes, clip_on=False, color=th["models"][key], markersize=6.5)
    ax.annotate(name, (0.04, 1.04), xycoords="axes fraction", color=th["ink"], fontsize=9.5,
                fontweight="semibold", va="bottom")


def map_frame(ax, th):
    ax.coastlines(resolution="50m", linewidth=0.4, color=th["map_ink"])
    ax.spines["geo"].set_edgecolor(th["line"])
    ax.spines["geo"].set_linewidth(0.6)


def colorbar(fig, mappable, axes, th, label, ticks):
    cb = fig.colorbar(mappable, ax=axes, orientation="horizontal", fraction=0.05, pad=0.05, aspect=60,
                      shrink=0.5, ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=th["muted"], labelcolor=th["muted"], length=0, labelsize=7.5)
    cb.set_label(label, color=th["muted"], fontsize=8)
    return cb


def when(d, key):
    return np.datetime64(int(d[key]), "m").astype(datetime).replace(tzinfo=timezone.utc)


def forecast_maps(d, th, out):
    levels = np.arange(-22, 23, 4)                          # 11 bands of 4 °C, zero in the middle band
    cm, norm = cmap(DIVERGING, len(levels) + 1), BoundaryNorm(levels, len(levels) + 1, extend="both")
    proj = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), subplot_kw=dict(projection=proj), dpi=DPI)
    style(fig, th)
    for ax, (key, name) in zip(axes, MODELS):
        lon, lat = np.meshgrid(d[f"{key}_map_lon"], d[f"{key}_map_lat"])
        t, z = d[f"{key}_t_map"], d[f"{key}_z_map"]
        if np.nanmean(z) > 5000:                            # geopotential in m2 s-2 -> height in m
            z = z / 9.80665
        ax.set_extent([-30, 45, 30, 72], crs=ccrs.PlateCarree())
        cf = ax.contourf(lon, lat, t, levels=levels, cmap=cm, norm=norm, extend="both",
                         transform=ccrs.PlateCarree())
        ax.contour(lon, lat, t, levels=levels, colors="#ffffff", linewidths=0.5, transform=ccrs.PlateCarree())
        zl = np.arange(1080, 1700, 40)
        cs = ax.contour(lon, lat, z, levels=zl, colors=th["map_ink"], linewidths=0.6, transform=ccrs.PlateCarree())
        ax.clabel(cs, cs.levels[::2], fontsize=6, fmt="%d", inline_spacing=2, colors=th["map_ink"])
        map_frame(ax, th)
        title(ax, th, key, name)
    colorbar(fig, cf, axes, th, "Temperature at 850 hPa (°C) · contours: geopotential height at 850 hPa (m)",
             levels)
    fig.savefig(out, facecolor=th["bg"], bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def ensemble_plume(d, th, out):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.25), sharey=True, dpi=DPI)
    style(fig, th)
    lo = min(float(d[f"{k}_turin"].min()) for k, _ in MODELS) - 1
    hi = max(float(d[f"{k}_turin"].max()) for k, _ in MODELS) + 1
    for ax, (key, name) in zip(axes, MODELS):
        col = th["models"][key]
        time = np.array([np.datetime64(int(v), "m").astype(datetime) for v in d[f"{key}_time"]])
        ens = d[f"{key}_turin"]
        ax.fill_between(time, ens.min(0), ens.max(0), color=col, alpha=0.15, linewidth=0)
        for m in ens:
            ax.plot(time, m, color=col, linewidth=1, alpha=0.65)
            ax.plot(time[-1], m[-1], "o", color=col, markersize=2, alpha=0.65)
        ax.plot(time, ens.mean(0), color=th["ink"], linewidth=2.5)
        ax.set_facecolor(th["bg"])
        ax.set_ylim(lo, hi)
        ax.grid(True, color=th["line"], linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(th["line"])
        ax.tick_params(colors=th["line"], labelcolor=th["muted"], labelsize=7, length=2.5)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        title(ax, th, key, name)
    axes[0].set_ylabel(f"Temperature at 850 hPa (°C)\n{TURIN}", color=th["muted"], fontsize=7.5)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, facecolor=th["bg"], bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def ensemble_spread(d, th, out):
    # 9 bands of 0.5 K. No separator lines here: the field is too fine-grained for them to read as bands.
    levels = np.arange(0, 4.6, 0.5)
    cm, norm = cmap(SEQUENTIAL, len(levels)), BoundaryNorm(levels, len(levels), extend="max")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), subplot_kw=dict(projection=ccrs.Robinson()), dpi=DPI)
    style(fig, th)
    lon, lat = np.meshgrid(d["spread_lon"], d["spread_lat"])
    for ax, (key, name) in zip(axes, MODELS):
        ax.set_global()
        cf = ax.contourf(lon, lat, d[f"{key}_spread"], levels=levels, cmap=cm, norm=norm, extend="max",
                         transform=ccrs.PlateCarree())
        ax.coastlines(resolution="110m", linewidth=0.35, color=th["map_ink"])
        ax.spines["geo"].set_edgecolor(th["line"])
        title(ax, th, key, name)
    colorbar(fig, cf, axes, th, "Ensemble spread of temperature at 850 hPa (standard deviation of 10 members, K)",
             levels[::1])
    fig.savefig(out, facecolor=th["bg"], bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--font-dir")
    ap.add_argument("--out-dir", default=HERE)
    a = ap.parse_args()
    setup_fonts(a.font_dir)
    d = dict(np.load(a.data))
    for name, th in THEMES.items():
        forecast_maps(d, th, os.path.join(a.out_dir, f"forecast_maps_{name}.png"))
        ensemble_plume(d, th, os.path.join(a.out_dir, f"ensemble_plume_{name}.png"))
        ensemble_spread(d, th, os.path.join(a.out_dir, f"ensemble_spread_{name}.png"))
    print("initial times:", {k: str(when(d, f"{k}_init")) for k, _ in MODELS})
    print("experiments:", {k: str(d[f"{k}_exp"]) for k, _ in MODELS})


if __name__ == "__main__":
    main()
