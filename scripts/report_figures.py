"""Reader-friendly figures for the project report.

Simplified versions of the E011, E013 and E017 figures and an up-to-date
station map, for readers without the project's background. They read the
same saved results as the record figures and train nothing. Percentages are
the median over stations of the share of PyIRI's mean squared error removed,
the metric every record uses.

- report_storm_history.png (E011): how many days of driver history help
  during storms. All storm hours and recovery for foF2, all storm hours for
  hmF2.
- report_storm_indices.png (E013): what each geomagnetic index contributes
  during storms, as the plain share removed by each input set.
- report_final_scorecard.png (E017): the final model on the locked test years,
  a few readouts instead of 21.
- report_station_map.png (E017): each test station coloured by the share
  removed by the network that never saw it, and 1,500 km shading around the
  103 training stations (E017's pre-set distance band edge; left out, 38 of
  39 stations within it beat PyIRI). This replaces E010's map for the
  report, since the final model (103 stations, 2023 and 2024) supersedes
  E010's 49 stations and E014 changed its high-latitude reading.
- report_distance.png (E017): the held-out foF2 share against distance to the
  nearest training station, by E017's pre-set bands. The report version of
  E010's distance figure, and the reason for the map's 1,500 km shading.
- report_network.png: the model's structure, from models/v1/manifest.json:
  the 61 inputs by group, the MLP, and how PyIRI's basis turns its outputs
  into corrected foF2 and hmF2. A simpler version of notes/pipeline.png.
- report_dataset.png: the final dataset (splits/v4.json) in numbers, and
  hourly foF2 per year by role against monthly F10.7. It reads the test
  years unblanked to count them; nothing is scored.

    PYTHONPATH=src python3 scripts/report_figures.py --out report/figures
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402

# Reference palette, light mode, as in e002_figure.py.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#c3c2bb"
# Blue ramp steps 250, 400 and 600 for ordered input sets (E013).
BLUE_LIGHT, BLUE_MID, BLUE_DARK = "#86b6ef", "#3987e5", "#184f95"
DPI = 200
# Station map: the reach is E017's pre-set distance band edge, shaded amber, a
# hue the gain scale does not use, as in e010_figure.py.
REACH_KM = 1500
TINT, TINT_EDGE = "#f5d38a", "#c98500"
# The E017 stations where the held-out network loses to PyIRI.
NAMES = {"JB57N": "Jang Bogo", "LL721": "Lualualei, Hawaii", "CW46O": "Casey"}
FOF2 = "Peak density (foF2)"
HMF2 = "Peak height (hmF2)"
MSE = "Error: mean squared error."


def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})


def clean(ax, grid_axis: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def arm_shares(df: pd.DataFrame, p: str, phase: str, min_n: int = 50) -> pd.DataFrame:
    """Median over stations of 1 - (RMSE / PyIRI RMSE)^2, one row per seed."""
    d = df[(df.param == p) & (df.phase == phase) & (df.n >= min_n)]
    t = d.pivot_table(index=["seed", "station"], columns="model", values="rmse")
    return pd.DataFrame({m: (1 - (t[m] / t["0"]) ** 2).groupby("seed").median()
                         for m in t.columns if m != "0"})


def title(fig, head: str, sub: str, y: float = 0.985) -> None:
    fig.text(0.015, y, head, fontsize=14.5, color=INK, va="top", weight="bold")
    fig.text(0.015, y - 0.065, sub, fontsize=10.5, color=INK_2, va="top",
             linespacing=1.45)


def storm_history(e011: str, out: str) -> None:
    """E011: bars by days of history, 1 day highlighted, whiskers over seeds."""
    df = pd.read_csv(os.path.join(e011, "per_station.csv"))
    arms = ("W0", "W1", "W2", "W3")
    ticks = ["latest\nonly", "1 day", "2 days", "3 days"]
    panels = (("foF2", "all", f"{FOF2}\nwhole storm"),
              ("foF2", "recovery", f"{FOF2}\nrecovery, 1 to 3 days after the peak"),
              ("hmF2", "all", f"{HMF2}\nwhole storm"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), sharey=True, facecolor=SURFACE)
    for ax, (p, phase, name) in zip(axes, panels):
        clean(ax, "y")
        t = arm_shares(df, p, phase)[list(arms)]
        med, lo, hi = t.median(), t.min(), t.max()
        x = np.arange(len(arms))
        colors = [BLUE if a == "W1" else GRAY for a in arms]
        ax.bar(x, med, width=0.62, color=colors, zorder=2)
        ax.vlines(x, lo, hi, color=INK_2, linewidth=1.4, zorder=3)
        for xi, m, h in zip(x, med, hi):
            ax.text(xi, h + 0.008, pct(m), ha="center", va="bottom", fontsize=10.5,
                    color=INK, weight="bold" if xi == 1 else "normal")
        ax.set_xticks(x, ticks)
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        ax.set_ylim(0, 0.42)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v)))
    axes[0].set_ylabel("share of PyIRI's error removed")
    fig.text(0.5, 0.115, "days of past space-weather data the network sees",
             ha="center", color=INK_2, fontsize=10.5)
    title(fig, "During storms, one day of space-weather history is enough",
          "Networks given 0 to 3 days of past space weather, scored on 58 storms held "
          "out of training.")
    fig.text(0.015, 0.02, "Blue: the final model's setting. Bars: median over 49 "
             "stations. Whiskers: range over 3 training runs. " + MSE,
             fontsize=9, color=INK_2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.25, wspace=0.08)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def storm_indices(e013: str, out: str) -> None:
    """E013: share removed in storms by each input set, horizontal bars."""
    df = pd.read_csv(os.path.join(e013, "per_station.csv"))
    rows = (("NG", "no geomagnetic index", GRAY),
            (None, "", None),
            ("Kp", "Kp only", BLUE_LIGHT), ("Dst", "Dst only", BLUE_LIGHT),
            ("AE", "AE only", BLUE_LIGHT),
            (None, "", None),
            ("noKp", "all but Kp", BLUE_MID), ("noDst", "all but Dst", BLUE_MID),
            ("noAE", "all but AE", BLUE_MID),
            (None, "", None),
            ("D", "all three (final model)", BLUE_DARK))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True, facecolor=SURFACE)
    y = np.arange(len(rows))
    for ax, (p, name) in zip(axes, (("foF2", FOF2), ("hmF2", HMF2))):
        clean(ax, "x")
        t = arm_shares(df, p, "all")
        none, full = t["NG"].median(), t["D"].median()
        ax.axvspan(none, full, color=BLUE, alpha=0.07, zorder=0, lw=0)
        for yi, (arm, _, color) in zip(y, rows):
            if arm is None:
                continue
            m, lo, hi = t[arm].median(), t[arm].min(), t[arm].max()
            ax.barh(yi, m, height=0.68, color=color, zorder=2)
            ax.hlines(yi, lo, hi, color=INK_2, linewidth=1.4, zorder=3)
            ax.text(hi + 0.006, yi, pct(m), va="center", fontsize=10, color=INK,
                    weight="bold" if arm == "D" else "normal")
        ax.text((none + full) / 2, -0.95, "storm skill from\nthe three indices",
                ha="center", va="bottom", fontsize=8.5, color=BLUE_DARK)
        ax.set_xlim(0, 0.4)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v)))
        ax.set_xlabel("share of PyIRI's error removed during storms")
        ax.set_title(name, loc="left", fontsize=11.5, color=INK, pad=26)
    axes[0].set_yticks(y, [label for _, label, _ in rows])
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(len(rows) - 0.4, -1.1)
    title(fig, "Any one geomagnetic index carries most of the storm skill; "
               "all three do slightly better",
          "Scored on 58 held-out storms. Kp: global disturbance. Dst: storm strength. "
          "AE: auroral activity.")
    fig.text(0.015, 0.02, "Shaded: the skill the three indices add together. Bars: "
             "median over 49 stations. Whiskers: range over 3 training runs. " + MSE,
             fontsize=9, color=INK_2)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.74, bottom=0.17, wspace=0.08)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def scorecard(e017: str, out: str) -> None:
    """E017: selected readouts, final model against a simple offset."""
    s = json.load(open(os.path.join(e017, "summary.json")))
    assert not s["smoke"], "this summary is a smoke run"
    s = s["summary"]
    seen = (("all", "all of 2023 and 2024"), ("quiet", "quiet conditions"),
            ("G1", "geomagnetic storms"), ("event 2024-05-11", "May 2024 extreme storm"),
            ("F10.7 >= 200", "very high solar activity"),
            ("QD high", "high magnetic latitudes"))
    new = (("all", "all left-out stations"),
           ("new, under 500 km", "within 500 km of a training station"),
           ("new, 500-1500 km", "500 to 1,500 km away"),
           ("new, over 1500 km", "more than 1,500 km away"))
    y_seen = np.arange(len(seen))
    y_new = np.arange(len(new)) + len(seen) + 1.3
    h = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.6), sharey=True, facecolor=SURFACE)
    for ax, (p, name) in zip(axes, (("foF2", FOF2), ("hmF2", HMF2))):
        clean(ax, "x")
        ax.axvline(0, color=INK_2, linewidth=1, zorder=1)
        for yi, (key, _) in zip(y_seen, seen):
            r = s[f"{p} {key} seen"]
            m, b = r["seen"]["share_rung0"], r["2"]["share_rung0"]
            ax.barh(yi - h / 2, m, height=h, color=BLUE, zorder=2)
            ax.barh(yi + h / 2, b, height=h, color=GRAY, zorder=2)
            ax.text(max(m, 0) + 0.008, yi - h / 2, pct(m), va="center", fontsize=9.5,
                    color=INK)
        for yi, (key, _) in zip(y_new, new):
            m = s[f"{p} {key} new"]["new"]["share_rung0"]
            ax.barh(yi, m, height=h * 1.4, color=ORANGE, zorder=2)
            ax.text(max(m, 0) + 0.008, yi, pct(m), va="center", fontsize=9.5, color=INK)
        ax.set_xlim(-0.05, 0.72)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v)))
        ax.set_xlabel("share of PyIRI's error removed")
        base, model = s[f"{p} all seen"]["0"]["median"], s[f"{p} all seen"]["seen"]["median"]
        unit = "MHz" if p == "foF2" else "km"
        fmt = "{:.2f}" if p == "foF2" else "{:.0f}"
        ax.set_title(f"{name}\ntypical error: PyIRI {fmt.format(base)} {unit}, "
                     f"model {fmt.format(model)} {unit}",
                     loc="left", fontsize=11, color=INK, linespacing=1.5)
    axes[0].set_yticks(np.r_[y_seen, y_new], [t for _, t in seen] + [t for _, t in new])
    axes[0].tick_params(axis="y", length=0)
    axes[0].text(-0.05, len(seen) + 0.35, "At stations left out of training:",
                 transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=10.5, color=INK, weight="bold")
    axes[0].set_ylim(y_new[-1] + 0.6, -0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, label="final model"),
               plt.Rectangle((0, 0), 1, 1, color=GRAY,
                             label="simple fix: each station's average error removed"),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE,
                             label="model trained without the station")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.865),
               ncol=3, frameon=False, fontsize=10, labelcolor=INK_2)
    title(fig, "The final model removes about 30% of PyIRI's error in years it never saw",
          "Test years 2023 and 2024, held out of all training and design choices.",
          y=0.99)
    fig.text(0.015, 0.015, "Bars: median over stations (48 for most rows). Very high "
             "solar activity: daily F10.7 of 200 or more. " + MSE + "\nThe released "
             "model keeps PyIRI's peak height when the 81-day mean F10.7 exceeds 157.",
             fontsize=9, color=INK_2, linespacing=1.45)
    fig.subplots_adjust(left=0.235, right=0.98, top=0.76, bottom=0.16, wspace=0.08)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def station_map(e017: str, splits: str, out: str) -> None:
    """World map: held-out foF2 share at each test station, 2023 and 2024."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.geodesic import Geodesic
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    st = json.load(open(splits))["station"]["stations"]
    st = {c: v for c, v in st.items() if v["admitted"]}
    df = pd.read_csv(os.path.join(e017, "per_station.csv"))
    d = df[(df.readout == "all") & (df.param == "foF2") & (df.n >= 100)]
    t = d.pivot_table(index="station", columns="model", values="rmse")
    share = (1 - (t["new"] / t["0"]) ** 2).rename("share").to_frame()
    share["lat"] = [st[c]["lat"] for c in share.index]
    share["lon"] = [st[c]["lon"] for c in share.index]
    rest = [c for c in st if c not in share.index]

    bounds = (-1.0, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 1.0)
    colors = ("#d03b3b", "#f4a3a2", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
    cmap, norm = ListedColormap(colors), BoundaryNorm(bounds, len(colors))
    proj = ccrs.EqualEarth()
    pc = ccrs.PlateCarree()
    geod = Geodesic()
    disks = []
    for c in st:
        lon, lat = st[c]["lon"], st[c]["lat"]
        ring = np.asarray(geod.circle(lon, lat, REACH_KM * 1000, n_samples=360,
                                      endpoint=False))
        pole = np.sign(lat) * 90
        if geod.inverse((lon, lat), (0, pole))[0, 0] < REACH_KM * 1000:
            # a circle around a pole: close it along the pole in lon/lat, as in E010
            lo = (ring[:, 0] + 180) % 360 - 180
            k = np.argsort(lo)
            edge = np.interp(180, lo[k], ring[k, 1], period=360)
            ring = np.vstack([[-180, edge], np.c_[lo[k], ring[k, 1]], [180, edge],
                              [180, pole], [-180, pole]])
            disks.append(proj.project_geometry(Polygon(ring), pc))
        else:
            disks.append(proj.project_geometry(Polygon(ring), ccrs.Geodetic()))
    reach = unary_union(disks)

    fig = plt.figure(figsize=(12, 8.6), facecolor=SURFACE)
    ax = fig.add_axes((0.01, 0.18, 0.98, 0.6), projection=proj)
    ax.set_global()
    ax.set_facecolor(SURFACE)
    ax.add_feature(cfeature.LAND, facecolor=GRID, edgecolor="none", zorder=1)
    ax.add_geometries([reach], crs=proj, facecolor=TINT, alpha=0.45,
                      edgecolor=TINT_EDGE, linewidth=0.8, zorder=1.5)
    ax.coastlines("110m", color=MUTED, linewidth=0.5, zorder=2)
    ax.gridlines(color=GRID, linewidth=0.5, zorder=0)
    ax.scatter([st[c]["lon"] for c in rest], [st[c]["lat"] for c in rest], s=22,
               facecolor=SURFACE, edgecolor=MUTED, linewidth=1, transform=pc, zorder=3)
    for lose, marker, size in ((False, "o", 70), (True, "v", 95)):
        m = (share.share < 0) == lose
        ax.scatter(share.lon[m], share.lat[m], c=share.share[m], cmap=cmap, norm=norm,
                   marker=marker, s=size, edgecolor=INK, linewidth=0.8, transform=pc,
                   zorder=5)
    for c, r in share[share.share < 0].iterrows():
        ax.annotate(f"{NAMES.get(c, c)}  {100 * r.share:+.0f}%", xy=(r.lon, r.lat),
                    xycoords=pc._as_mpl_transform(ax), xytext=(8, -3),
                    textcoords="offset points", fontsize=9.5, color=INK, zorder=6)
    cax = fig.add_axes((0.28, 0.14, 0.44, 0.022))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", spacing="uniform", ticks=bounds[1:-1])
    cb.ax.set_xticklabels([f"{100 * b:+.0f}%" if b else "0" for b in bounds[1:-1]])
    cb.set_label("share of PyIRI's foF2 error removed, by a model that never saw "
                 "the station", color=INK_2, fontsize=10)
    cb.ax.tick_params(colors=INK_2, labelsize=9.5)
    cb.outline.set_edgecolor(MUTED)
    better = int((share.share > 0).sum())
    km = d.groupby("station").nearest_train_km.first().reindex(share.index)
    near = share.share[km < REACH_KM]
    far = share.share[km >= REACH_KM]
    near_better = int((near > 0).sum())
    handles = [Line2D([], [], marker="o", ls="", mfc=colors[4], mec=INK, ms=9,
                      label="test station, model beats PyIRI"),
               Line2D([], [], marker="v", ls="", mfc=colors[0], mec=INK, ms=9,
                      label="test station, model worse than PyIRI"),
               Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=MUTED, ms=6,
                      label="used in training, no 2023 or 2024 data to score"),
               Patch(facecolor=TINT, alpha=0.45, edgecolor=TINT_EDGE,
                     label=f"within {REACH_KM:,} km of a training station, the range "
                           "where new sites reliably gain")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.875),
               ncol=2, frameon=False, fontsize=10, labelcolor=INK_2)
    title(fig, f"The model beats PyIRI at {better} of {len(share)} stations it never "
               "trained on",
          f"Peak density (foF2) in 2023 and 2024. Each station is scored by a model trained without "
          f"it. Median gain {pct(share.share.median())}.")
    fig.text(0.015, 0.02, f"Left out, stations within {REACH_KM:,} km of a training "
             f"station beat PyIRI at {near_better} of {len(near)} (median gain "
             f"{pct(near.median())}); farther, at {int((far > 0).sum())} of {len(far)} "
             f"(median {pct(far.median())}).\nLualualei and Casey were farther when left "
             "out. The polar cap stays unreliable even near a training station "
             "(Jang Bogo). " + MSE,
             fontsize=9, color=INK_2, linespacing=1.45)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def distance(e017: str, out: str) -> None:
    """E017: held-out foF2 share against distance to the nearest training station."""
    df = pd.read_csv(os.path.join(e017, "per_station.csv"))
    d = df[(df.readout == "all") & (df.param == "foF2") & (df.n >= 100)]
    t = d.pivot_table(index="station", columns="model", values="rmse")
    share = 1 - (t["new"] / t["0"]) ** 2
    seen = (1 - (t["seen"] / t["0"]) ** 2).median()
    km = d.groupby("station").nearest_train_km.first().reindex(share.index) / 1000
    bands = (0, 0.5, REACH_KM / 1000, 4.0)
    assert km.max() < bands[-1]

    fig, ax = plt.subplots(figsize=(11, 6.2), facecolor=SURFACE)
    clean(ax, "y")
    ax.axhline(0, color=INK_2, linewidth=1, zorder=1)
    ax.text(bands[-1] - 0.03, -0.015, "PyIRI as shipped", ha="right", va="top",
            fontsize=9.5, color=INK_2)
    ax.axhline(seen, color=MUTED, linewidth=1, ls=(0, (4, 3)), zorder=1)
    ax.text(bands[-1] - 0.03, seen + 0.012, f"stations it trained on: {pct(seen)}",
            ha="right", va="bottom", fontsize=9.5, color=INK_2)
    ax.axvspan(0, bands[2], color=TINT, alpha=0.35, lw=0, zorder=0)
    ax.axvline(bands[2], color=TINT_EDGE, linewidth=1.2, zorder=1)
    lose = share < 0
    ax.scatter(km[~lose], share[~lose], s=55, color=BLUE, edgecolor=SURFACE,
               linewidth=1.2, zorder=3)
    ax.scatter(km[lose], share[lose], s=75, marker="v", color="#d03b3b",
               edgecolor=SURFACE, linewidth=1.2, zorder=3)
    polar = {"JB57N", "CW46O"}
    for c in share.index[lose]:
        right = km[c] > 3.0
        ax.annotate(NAMES.get(c, c) + (" (polar cap)" if c in polar else ""),
                    (km[c], share[c]), xytext=(-8 if right else 8, -4),
                    textcoords="offset points", fontsize=9.5, color=INK,
                    ha="right" if right else "left")
    for a, b in zip(bands[:-1], bands[1:]):
        m = (km >= a) & (km < b)
        med = share[m].median()
        ax.plot([a, b], [med, med], color=BLUE_DARK, linewidth=2.4, zorder=2)
        ax.text((a + b) / 2, 0.66, f"beats PyIRI at\n{int((share[m] > 0).sum())} of "
                f"{int(m.sum())}", ha="center", va="top", fontsize=10, color=INK,
                linespacing=1.35)
    ax.set_xlim(0, bands[-1])
    ax.set_ylim(-0.4, 0.7)
    ax.set_xticks(np.arange(0, 4.5, 0.5), [f"{x:,.0f}" for x in np.arange(0, 4500, 500)])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v)))
    ax.set_xlabel("distance to the nearest station the model trained on, km")
    ax.set_ylabel("share of PyIRI's foF2 error removed")
    title(fig, f"New sites gain reliably within {REACH_KM:,} km of a training station",
          "Peak density (foF2), 2023 and 2024. Each dot is a station scored by a model "
          "trained without it.")
    fig.text(0.015, 0.02, "Dark lines: median per distance band. The band edges were "
             "fixed before testing; only 9 test stations lie beyond 1,500 km. " + MSE,
             fontsize=9, color=INK_2)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.83, bottom=0.17)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def network(manifest: str, out: str) -> None:
    """The model's structure: inputs, the MLP, and how PyIRI turns it into foF2."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    m = json.load(open(manifest))
    arch, n_in = m["architecture"], m["inputs"]["count"]
    hidden, modes = arch["hidden"], arch["modes_per_parameter"]
    n_out = modes * len(arch["outputs"])
    weights = (n_in + 1) * hidden + (hidden + 1) * hidden + (hidden + 1) * n_out
    groups = pd.Series(m["inputs"]["groups"]).value_counts()
    n_solar = int(groups.filter(like="f107").sum())
    n_doy = int(groups.filter(like="doy").sum())
    n_geo = n_in - n_solar - n_doy
    assert n_geo == int(groups.filter(regex="kp|dst|ae").sum()), groups

    W, H = 13.0, 6.6
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    LEARN, LEARN_EDGE, PYIRI = "#e6f0fc", BLUE, "#f0efec"

    def box(x, y, w, h, head, body, face=SURFACE, edge=INK_2, lw=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=face, edgecolor=edge, linewidth=lw))
        ax.text(x + 0.18, y + h - 0.2, head, fontsize=11, weight="bold", color=INK,
                va="top")
        ax.text(x + 0.18, y + h - 0.55, body, fontsize=9.5, color=INK_2, va="top",
                linespacing=1.45)

    def arrow(a, b, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14,
                                     color=INK_2, linewidth=1.3, shrinkA=0, shrinkB=0, **kw))

    # inputs
    bw, bh = 3.2, 1.05
    rows = (4.05, 2.75, 1.45)
    box(0.3, rows[0], bw, bh, "Solar activity",
        f"F10.7 today, yesterday and its\n81-day mean ({n_solar} numbers)")
    box(0.3, rows[1], bw, bh, "Geomagnetic activity",
        f"Kp, Dst and AE over the past\n24 hours ({n_geo} numbers)")
    box(0.3, rows[2], bw, bh, "Season",
        f"day of the year ({n_doy} numbers)")

    # the network, a node-link sketch with a few nodes per layer
    nx0, nx1 = 4.55, 4.95 + 3 * 1.35 + 0.65
    ax.add_patch(FancyBboxPatch((nx0, 1.2), nx1 - nx0, 3.95,
                                boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor=LEARN, edgecolor=LEARN_EDGE, linewidth=1.4))
    ax.text(nx0 + 0.18, 5.15 - 0.2, "Neural network", fontsize=11, weight="bold",
            color=INK, va="top")
    ax.text(nx1 - 0.18, 5.15 - 0.2, "learned in training", fontsize=9.5, color=BLUE_DARK,
            va="top", ha="right")
    cols = ((5, f"{n_in}\ninputs"), (7, f"{hidden}\nneurons"), (7, f"{hidden}\nneurons"),
            (6, f"{n_out}\noutputs"))
    xs = [4.95 + 0.2 + i * 1.35 for i in range(len(cols))]
    cy, gap, r = 3.05, 0.36, 0.1
    ys = [cy + (np.arange(n) - (n - 1) / 2) * gap for n, _ in cols]
    for (xa, ya), (xb, yb) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        for y0 in ya:
            for y1 in yb:
                ax.plot([xa, xb], [y0, y1], color=BLUE_LIGHT, linewidth=0.5, alpha=0.8,
                        zorder=2)
    for x, y, (_, label) in zip(xs, ys, cols):
        ax.scatter(np.full(len(y), x), y, s=110, color=BLUE, edgecolor=SURFACE,
                   linewidth=1.5, zorder=3)
        ax.text(x, 1.4, label, ha="center", va="bottom", fontsize=9.5, color=INK_2,
                linespacing=1.3)
    for y in rows:
        arrow((0.3 + bw, y + bh / 2), (xs[0] - 0.2, cy + (y + bh / 2 - cy) * 0.35))

    # PyIRI and the result
    rx, rw = 10.25, 2.5
    box(rx, rows[0], rw, bh, "Map patterns", "PyIRI's global patterns,\nat the station's place "
        "and time", face=PYIRI, edge=MUTED)
    box(rx, rows[1], rw, bh, "Correction", f"{modes} adjustments x {modes}\npatterns, "
        "for foF2 and hmF2")
    box(rx, rows[2], rw, bh, "Corrected foF2, hmF2", "PyIRI's own prediction\n+ the "
        "correction", edge=INK, lw=1.8)
    arrow((nx1, cy), (rx, rows[1] + bh / 2))
    arrow((rx + rw / 2, rows[0]), (rx + rw / 2, rows[1] + bh))
    arrow((rx + rw / 2, rows[1]), (rx + rw / 2, rows[2] + bh))

    title(fig, "How the model corrects PyIRI",
          "It reads recent space weather, never location; PyIRI's map patterns place "
          "the correction, so one model covers the globe.")
    fig.text(0.015, 0.03, f"{weights:,} weights per network; the final model averages "
             "5. Grey: PyIRI, unchanged. Blue: learned in training. foF2: peak electron "
             "density; hmF2: its height.",
             fontsize=9, color=INK_2)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def dataset(drivers: str, out: str) -> None:
    """The final dataset: hourly foF2 by year and role, against solar activity."""
    import final_data as fd
    from iricoeff import splits as sp

    # Counts only, so the test years are read unblanked; nothing is scored.
    hours, obs, pyiri, _, codes, _, _, spec = fd.load(lock_test=False, log=lambda *a: None)
    ok = np.isfinite(obs[0]) & np.isfinite(pyiri[0])
    role = sp.time_labels(spec, "year", hours).to_numpy()
    year = hours.year.to_numpy()
    years = np.arange(spec["years"][0], spec["years"][1] + 1)
    roles = (("train", "training", BLUE), ("val", "validation", "#1baf7a"),
             ("test", "test, locked", ORANGE))
    per = {r: np.array([ok[(year == y) & (role == r)].sum() for y in years])
           for r, _, _ in roles}
    total = sum(int(v.sum()) for v in per.values())
    used = np.isin(role, [r for r, _, _ in roles])
    total_h = int((np.isfinite(obs[1]) & np.isfinite(pyiri[1]))[used].sum())
    n_storms = len(spec["storms"])
    d = pd.read_parquet(drivers).set_index("datetime")
    f107 = d.f107.resample("MS").mean()[str(years[0]):str(years[-1])]
    yearly = d.f107.resample("YS").mean()
    yearly.index = yearly.index.year
    test_years = years[per["test"] > 0]
    busiest_train = yearly[years[per["train"] > 0]].max()
    assert yearly[test_years].min() > busiest_train

    fig = plt.figure(figsize=(12, 7.4), facecolor=SURFACE)
    tiles = ((f"{len(codes)}", "ionosonde stations"),
             (f"{years[-1] - years[0] + 1} years", f"{years[0]} to {years[-1]}"),
             (f"{total / 1e6:.1f} million", "hourly foF2 measurements"),
             (f"{n_storms}", "geomagnetic storms"))
    for i, (big, small) in enumerate(tiles):
        x = 0.015 + i * 0.245
        fig.text(x, 0.79, big, fontsize=22, color=INK, va="bottom")
        fig.text(x, 0.783, small, fontsize=10, color=INK_2, va="top")
    a1 = fig.add_axes((0.075, 0.53, 0.905, 0.16))
    a2 = fig.add_axes((0.075, 0.185, 0.905, 0.28), sharex=a1)
    for ax in (a1, a2):
        clean(ax, "y")
        for r, _, color in roles[1:]:
            for y in years[per[r] > 0]:
                ax.axvspan(y - 0.5, y + 0.5, color=color, alpha=0.1, lw=0, zorder=0)
    t = f107.index.year + (f107.index.month - 0.5) / 12 - 0.5
    a1.plot(t, f107.to_numpy(), color=INK_2, linewidth=1.6)
    a1.set_ylabel("F10.7 (sfu)")
    a1.set_title("Solar activity, monthly mean of the F10.7 radio flux", loc="left",
                 fontsize=10.5, color=INK)
    a1.tick_params(labelbottom=False)
    a1.set_ylim(0, None)
    bottom = np.zeros(len(years))
    for r, label, color in roles:
        a2.bar(years, per[r] / 1e3, bottom=bottom, width=0.7, color=color, label=label,
               zorder=2)
        bottom += per[r] / 1e3
    a2.set_ylim(0, bottom.max() * 1.08)
    a2.set_ylabel("thousands of hours")
    a2.set_title("Hourly foF2 measurements per year, by how they are used", loc="left",
                 fontsize=10.5, color=INK)
    a2.set_xticks(years, [str(y) for y in years])
    a2.set_xlim(years[0] - 0.6, years[-1] + 0.6)
    a2.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, frameon=False,
              fontsize=10, labelcolor=INK_2, handlelength=1.2)
    title(fig, "The dataset: 15 years of ionosonde measurements worldwide",
          "Hourly measurements from ground radars. The test years are more solar-active "
          "than any training year.", y=0.985)
    fig.text(0.015, 0.02, "Validation years set when training stops; test years were "
             "scored once. Hours within 3 days of a change of role are dropped.\n"
             f"Storms: Kp of 5 or more. Peak height (hmF2) has {total_h / 1e6:.1f} million hourly values.",
             fontsize=9, color=INK_2, linespacing=1.45)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e011", default="data/e011")
    ap.add_argument("--e013", default="data/e013")
    ap.add_argument("--e017", default="data/e017")
    ap.add_argument("--splits", default="splits/v4.json")
    ap.add_argument("--manifest", default="models/v1/manifest.json")
    ap.add_argument("--drivers", default="data/drivers_full.parquet")
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    storm_history(args.e011, os.path.join(args.out, "report_storm_history.png"))
    storm_indices(args.e013, os.path.join(args.out, "report_storm_indices.png"))
    scorecard(args.e017, os.path.join(args.out, "report_final_scorecard.png"))
    station_map(args.e017, args.splits, os.path.join(args.out, "report_station_map.png"))
    distance(args.e017, os.path.join(args.out, "report_distance.png"))
    network(args.manifest, os.path.join(args.out, "report_network.png"))
    dataset(args.drivers, os.path.join(args.out, "report_dataset.png"))


if __name__ == "__main__":
    main()
