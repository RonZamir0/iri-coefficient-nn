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
FOF2 = "Peak density (foF2)"
HMF2 = "Peak height (hmF2)"
WHAT = ("foF2 is the ionosphere's peak electron density, as a radio frequency; "
        "hmF2 is the height of that peak.")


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
          "Networks given 0 to 3 days of past solar and geomagnetic data, scored on 58 "
          "storms they never trained on.\nThe step from the latest values to one day "
          "helps at most stations; more days make no reliable difference.")
    fig.text(0.015, 0.02, "Blue: the setting used in the final model. Bars are the "
             "median over 49 stations; whiskers span 3 training runs. Three days beat "
             "one day at only 20 to 37\nof 49 stations depending on the run. " + WHAT,
             fontsize=9, color=INK_2, linespacing=1.45)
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
          "Networks given solar activity, season and some of three geomagnetic "
          "indices, scored on 58 storms they never trained on.\nKp measures "
          "disturbance worldwide, Dst the strength of the storm's ring current, "
          "AE activity in the auroral zones.")
    fig.text(0.015, 0.02, "The shaded band is what the three indices add together. "
             "Dropping any one index costs a little at most stations (31 to 44 of 49). "
             "Bars are the median over\n49 stations (48 for hmF2); whiskers span 3 "
             "training runs. " + WHAT, fontsize=9, color=INK_2, linespacing=1.45)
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
          "Scored once on 2023 and 2024, years kept out of all training and design "
          "choices. The gain is largest in storms and at high solar activity,\nsmaller "
          "far from any training station, and smaller for peak height.", y=0.99)
    fig.text(0.015, 0.015, "Error is mean squared error at each station; bars are the "
             "median over the stations with data (48 for most foF2 rows, 46 for hmF2; "
             "19 in the May 2024 storm, 7 at high latitudes).\nVery high solar activity "
             "is a daily F10.7 of 200 or more. The released model keeps PyIRI's own peak "
             "height when the 81-day mean F10.7 exceeds 157.\n" + WHAT,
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
    names = {"JB57N": "Jang Bogo", "LL721": "Lualualei, Hawaii", "CW46O": "Casey"}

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
        ax.annotate(f"{names.get(c, c)}  {100 * r.share:+.0f}%", xy=(r.lon, r.lat),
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
                     label=f"within {REACH_KM:,} km of a station the final model "
                           "trained on")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.875),
               ncol=2, frameon=False, fontsize=10, labelcolor=INK_2)
    title(fig, f"The model beats PyIRI at {better} of {len(share)} stations it never "
               "trained on",
          f"Peak electron density (foF2) in the test years 2023 and 2024. Each coloured "
          f"station is scored by a copy of the model trained without it\n(a fifth of "
          f"the stations are left out at a time). Median gain {pct(share.share.median())}. The losses are two "
          "polar-cap stations and Lualualei, 3,700 km from any training station.")
    fig.text(0.015, 0.02, f"{len(st)} stations trained the final model; {len(share)} "
             "have enough 2023 and 2024 data to score (100 hours or more). Left out, a "
             f"station within {REACH_KM:,} km of one still training beat PyIRI at\n"
             f"{near_better} of {len(near)}; farther, at {int((far > 0).sum())} of "
             f"{len(far)}, median gain {pct(far.median())}. Lualualei and Casey were farther "
             "when left out, though the shading now covers them. The polar cap\nstays "
             "unreliable even near a training station (Jang Bogo is 365 km from one). "
             "Error is mean squared error over all test hours.",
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
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    storm_history(args.e011, os.path.join(args.out, "report_storm_history.png"))
    storm_indices(args.e013, os.path.join(args.out, "report_storm_indices.png"))
    scorecard(args.e017, os.path.join(args.out, "report_final_scorecard.png"))
    station_map(args.e017, args.splits, os.path.join(args.out, "report_station_map.png"))


if __name__ == "__main__":
    main()
