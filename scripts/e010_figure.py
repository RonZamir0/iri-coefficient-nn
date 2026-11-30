"""Figure for E010: how a held-out station's gain falls with distance.

One dot per station: the share of PyIRI's MSE that the network removes at that
station (y), the median of 3 seeds, against the distance to the nearest station
the network trained on (x). Blue, the network that never saw the station (its
fold held out); orange, the network trained on all 49, at the same distance,
joined to the blue dot by a thin line. Zero is PyIRI as shipped. The steps are
the medians in E010's distance bins. Rows foF2 and hmF2; columns all test hours
and the test hours inside G1 storm windows.

A second figure maps the stations on an equal-area projection, each coloured
by the foF2 share removed by the network that never saw it, with a 2,000 km
circle around every station: the reach out to which E010's held-out gain
stayed reliable, measured mostly at mid-latitude stations. Circles around
stations below 20 or above 60 degrees quasi-dipole latitude are hatched as
not established. Those bands are conventional values chosen after seeing
E010's results. The map needs cartopy and Natural Earth's 110m land and
coastline.

    PYTHONPATH=src python3 scripts/e010_figure.py --e010 data/e010 \
        --out brain/experiments/E010_station_transfer.png \
        --map-out brain/experiments/E010_station_map.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402

# Reference palette, light mode, as in e002_figure.py.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
# Map gain classes: two reds for worse than PyIRI, then ColorBrewer YlGnBu
# without its yellow end, pale green to navy, in steps of 0.1. The reach is
# amber, a hue the gain scale does not use, so dots stand out on it.
GAIN_BOUNDS = (-0.7, -0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.7)
GAIN_COLORS = ("#e34948", "#f4a3a2", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0",
               "#0c2c84")
LAND, TINT, TINT_EDGE = "#e6e5e1", "#f5d38a", "#c98500"
REACH_KM = 2000
LOW_QD, HIGH_QD = 20.0, 60.0
NAMES = {"JB57N": "Jang Bogo", "TR170": "Tromso", "GA762": "Gakona",
         "HA419": "Hainan", "HO54K": "Hobart", "PSJ5J": "Port Stanley",
         "JI91J": "Jicamarca"}
MIN_N = 100
BINS = (0, 500, 1000, 2000, 6000)
MODELS = (("S", "network trained on all 49 stations", ORANGE),
          ("LSO", "network that never saw the station", BLUE))
CLASSES = (("all", "all test hours, 2014 and 2019"),
           ("G1", "test hours in G1 storms (Kp 5 or more)"))


def shares(df: pd.DataFrame, p: str, cname: str) -> pd.DataFrame:
    """Per station: distance and the median over seeds of each model's share."""
    d = df[(df.param == p) & (df["class"] == cname) & (df.years == "all")
           & (df.n >= MIN_N)]
    t = d.pivot_table(index=["seed", "station"], columns="model", values="rmse")
    out = pd.DataFrame({m: 1 - (t[m] / t["0"]) ** 2 for m, _, _ in MODELS})
    out = out.groupby("station").median()
    out["km"] = d.groupby("station").nearest_train_km.first()
    return out


def station_map(df: pd.DataFrame, stations: str, out: str) -> None:
    """World map: stations coloured by held-out foF2 share, 2,000 km reach."""
    import json

    import cartopy.crs as ccrs
    import PyIRI.sh_library as shl
    import cartopy.feature as cfeature
    from cartopy.geodesic import Geodesic
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    t = shares(df, "foF2", "all")
    inv = {s["ursi"]: s for s in json.load(open(stations))}
    t["lat"] = [inv[c]["lat"] for c in t.index]
    t["lon"] = [inv[c]["lon"] for c in t.index]
    t["qd"], _ = shl.Apex(t.lat.to_numpy(), t.lon.to_numpy(), pd.Timestamp(2015, 1, 1),
                          "GEO_2_MLT")
    mid = ((t.qd.abs() >= LOW_QD) & (t.qd.abs() < HIGH_QD)).to_numpy()
    proj = ccrs.EqualEarth()
    geod = Geodesic()
    disks = []
    for lon, lat in zip(t.lon, t.lat):
        ring = np.asarray(geod.circle(lon, lat, REACH_KM * 1000, n_samples=360,
                                      endpoint=False))
        pole = np.sign(lat) * 90
        if geod.inverse((lon, lat), (0, pole))[0, 0] < REACH_KM * 1000:
            # a circle around a pole: close it along the pole in lon/lat
            lo = (ring[:, 0] + 180) % 360 - 180
            k = np.argsort(lo)
            edge = np.interp(180, lo[k], ring[k, 1], period=360)
            ring = np.vstack([[-180, edge], np.c_[lo[k], ring[k, 1]], [180, edge],
                              [180, pole], [-180, pole]])
            disks.append(proj.project_geometry(Polygon(ring), ccrs.PlateCarree()))
        else:
            disks.append(proj.project_geometry(Polygon(ring), ccrs.Geodetic()))
    reach = unary_union([x for x, m in zip(disks, mid) if m])
    unsure = unary_union([x for x, m in zip(disks, mid) if not m]).difference(reach)

    fig = plt.figure(figsize=(12, 8), facecolor=SURFACE)
    ax = fig.add_axes((0.01, 0.1, 0.98, 0.69), projection=proj)
    ax.set_global()
    ax.set_facecolor(SURFACE)
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)
    ax.add_geometries([reach], crs=proj, facecolor=TINT, alpha=0.5,
                      edgecolor=TINT_EDGE, linewidth=0.8, zorder=2)
    plt.rcParams["hatch.linewidth"] = 0.6
    ax.add_geometries([unsure], crs=proj, facecolor="none", edgecolor=MUTED,
                      hatch="////", linewidth=0.8, linestyle="--", zorder=2)
    ax.coastlines("110m", color=MUTED, linewidth=0.5, zorder=3)
    ax.gridlines(color=GRID, linewidth=0.5, zorder=0)
    cmap = ListedColormap(GAIN_COLORS)
    norm = BoundaryNorm(GAIN_BOUNDS, cmap.N)
    for lose, marker in ((False, "o"), (True, "v")):
        m = (t.LSO < 0) == lose
        ax.scatter(t.lon[m], t.lat[m], c=t.LSO[m], cmap=cmap, norm=norm,
                   marker=marker, s=80 if lose else 60, edgecolor=INK,
                   linewidth=0.8, transform=ccrs.PlateCarree(), zorder=5)
    for c, r in t[t.LSO < 0].iterrows():
        ax.annotate(f"{NAMES.get(c, c)} {r.LSO:+.2f}", xy=(r.lon, r.lat),
                    xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                    xytext=(7, -3), textcoords="offset points", fontsize=8.5,
                    color=INK, zorder=6)
    cax = fig.add_axes((0.3, 0.07, 0.4, 0.022))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", spacing="uniform",
                      ticks=GAIN_BOUNDS[1:-1])
    cb.ax.set_xticklabels([f"{b:+.1f}" if b else "0" for b in GAIN_BOUNDS[1:-1]])
    cb.set_label("share of PyIRI's foF2 error removed at the station, by the "
                 "network that never saw it", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8.5)
    cb.outline.set_edgecolor(MUTED)
    handles = [Line2D([], [], marker="o", ls="", mfc=GAIN_COLORS[4], mec=INK,
                      label="station, better than PyIRI"),
               Line2D([], [], marker="v", ls="", mfc=GAIN_COLORS[0], mec=INK, ms=8,
                      label="station, worse than PyIRI"),
               Patch(facecolor=TINT, alpha=0.5, edgecolor=TINT_EDGE,
                     label=f"within {REACH_KM:,} km of a mid-latitude station"),
               Patch(facecolor="none", edgecolor=MUTED, hatch="////", linestyle="--",
                     label=f"within {REACH_KM:,} km of an equatorial, auroral or polar "
                           "station only: reach not established")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.855),
               ncol=2, frameon=False, fontsize=9, labelcolor=INK_2)
    better = int((t.LSO > 0).sum())
    fig.suptitle("E010: where the correction reaches\n"
                 f"foF2 in 2014 and 2019, median of 3 seeds; each station is scored "
                 f"by a network that never saw it, which beats PyIRI at {better} of "
                 f"{len(t)}.\nThe gain held out to about {REACH_KM:,} km, measured mostly "
                 f"at mid-latitude stations. Hatched: around stations below {LOW_QD:.0f} "
                 f"or above {HIGH_QD:.0f} degrees\nmagnetic latitude, bands chosen after "
                 "seeing these results", x=0.01, ha="left",
                 color=INK, fontsize=11.5)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e010", default="data/e010")
    ap.add_argument("--out", default="brain/experiments/E010_station_transfer.png")
    ap.add_argument("--map-out", default="brain/experiments/E010_station_map.png")
    ap.add_argument("--stations", default="data/stations.json")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.e010, "per_station.csv"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), facecolor=SURFACE, sharex=True)
    for row, p in enumerate(("foF2", "hmF2")):
        tabs = [shares(df, p, c) for c, _ in CLASSES]
        lo = min(float(t[["S", "LSO"]].min().min()) for t in tabs)
        hi = max(float(t[["S", "LSO"]].max().max()) for t in tabs)
        pad = 0.05 * (hi - lo)
        for col, ((_, cname), t) in enumerate(zip(CLASSES, tabs)):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            x = t.km / 1000
            ax.axhline(0, color=INK_2, linewidth=1, zorder=1)
            ax.text(4.6, -0.01, "PyIRI as shipped", color=INK_2, fontsize=8.5,
                    ha="center", va="top")
            ax.vlines(x, t.LSO, t.S, color=MUTED, linewidth=0.8, zorder=2)
            for m, label, color in MODELS:
                ax.scatter(x, t[m], s=40, color=color, edgecolor=SURFACE,
                           linewidth=1.2, zorder=3, label=label)
                med = [np.median(t[m][(t.km >= a) & (t.km < b)])
                       for a, b in zip(BINS[:-1], BINS[1:])]
                ax.stairs(med, np.array(BINS) / 1000, color=color, linewidth=2,
                          zorder=4, baseline=None)
            better = int((t.LSO > 0).sum())
            ax.text(0.97, 0.96, f"never saw the station: better than PyIRI at "
                    f"{better} of {len(t)}\nsteps are medians by distance band",
                    transform=ax.transAxes, color=INK, fontsize=8.5, va="top",
                    ha="right", linespacing=1.4)
            ax.set_xlim(0, 6)
            ax.set_ylim(lo - pad, hi + 4 * pad)
            ax.set_ylabel(f"share of PyIRI's {p} error removed", color=INK_2)
            if row == 1:
                ax.set_xlabel("distance to the nearest training station, 1000 km",
                              color=INK_2)
            ax.set_title(f"{p}, {cname}", loc="left", color=INK, fontsize=10.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper left",
               bbox_to_anchor=(0.005, 0.935), ncol=2, frameon=False, fontsize=8.5,
               labelcolor=INK_2)
    fig.suptitle("E010: how much of the network's gain reaches stations it never "
                 "trained on\none dot per station, median of 3 seeds; above the "
                 "zero line the network beats PyIRI", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")
    station_map(df, args.stations, args.map_out)


if __name__ == "__main__":
    main()
