"""Figure for E014: high-latitude transfer once nearby high-latitude stations train.

Share of PyIRI's MSE removed at each station by the network that never saw it
(median of 3 seeds), all test hours of 2014 and 2019, against the distance to
the nearest training station. Gakona, Tromso and Jang Bogo are drawn as an
arrow from v1 (49 stations, as E010) to v2 (59 stations, D16), so each
arrow shows the station gaining a neighbour and what that did to its share.
The added stations scored in the test years are plotted at their v2 place.
Grey dots are the mid-latitude stations in v2; the blue line and band are
E012's mid-latitude fit and its 95% interval for a new station. Columns foF2
and hmF2.

    PYTHONPATH=src python3 scripts/e014_figure.py --e014 data/e014 \
        --out brain/experiments/E014_highlat_transfer.png
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e012_latitude_regime as e12                       # noqa: E402

# Reference palette, light mode, as in e012_figure.py.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
OLD = {"GA762": "Gakona", "TR170": "Tromso", "JB57N": "Jang Bogo"}
NEW = {"EI764": "Eielson", "MM168": "Murmansk", "SO166": "Sodankyla", "THJ77": "Thule",
       "YA462": "Yakutsk"}
MIN_N = 100
STACK_KM = 600          # labels of stations closer than this are stacked to the right


def label_all(ax, pts):
    """Name each point; the crowd near zero distance gets a stacked column of
    labels joined to its points by thin lines."""
    near = sorted((p for p in pts if p[0] < STACK_KM / 1000), key=lambda p: -p[1])
    lo, hi = ax.get_ylim()
    gap = 0.075 * (hi - lo)
    y = max(p[1] for p in near) + gap if near else 0
    for x, yv, name in near:
        y = min(y - gap, yv) if near.index((x, yv, name)) else yv + gap
        ax.annotate(name, (x, yv), xytext=(0.7, y), textcoords="data", fontsize=9,
                    color=INK_2, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7,
                                    shrinkA=0, shrinkB=3))
    for x, yv, name in pts:
        if x >= STACK_KM / 1000:
            ax.annotate(name, (x, yv), xytext=(7, -10), textcoords="offset points",
                        fontsize=9, color=INK_2)


def shares(df, arm, p, m):
    d = df[(df.arm == arm) & (df.param == p) & (df["class"] == "all") & (df.n >= MIN_N)]
    t = d.pivot_table(index=["station", "seed"], columns="model", values="rmse")
    g = (1 - (t[m] / t["0"]) ** 2).groupby("station").median()
    return g, d.groupby("station").nearest_train_km.first()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e014", default="data/e014")
    ap.add_argument("--e012", default="data/e012/per_station.csv")
    ap.add_argument("--out", default="brain/experiments/E014_highlat_transfer.png")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.e014, "per_station.csv"))
    e012 = pd.read_csv(args.e012)

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2,
                         "ytick.color": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True, facecolor=SURFACE)
    for ax, p in zip(axes, ("foF2", "hmF2")):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ref = e012[(e012.param == p) & (e012["class"] == "all") & (e012.band == "mid")]
        a, b, interval = e12.line_fit(ref.d.to_numpy() / 1000, ref.g.to_numpy())
        x = np.linspace(0, 6, 200)
        lo, hi = interval(x)
        ax.fill_between(x, lo, hi, color=BLUE, alpha=0.10, lw=0)
        ax.plot(x, a + b * x, color=BLUE, lw=2)
        ax.axhline(0, color=INK_2, lw=1)

        g1, d1 = shares(df, "V1", p, "LSO")
        g2, d2 = shares(df, "V2", p, "LSO")
        mid = [c for c in g2.index if c in set(ref.station)]
        pts = []
        ax.scatter(d2[mid] / 1000, g2[mid], s=22, c=MUTED, alpha=0.6, lw=0, zorder=2)
        for c, name in OLD.items():
            if c not in g1.index or c not in g2.index:
                continue
            ax.annotate("", (d2[c] / 1000, g2[c]), (d1[c] / 1000, g1[c]),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6,
                                        shrinkA=4, shrinkB=4))
            ax.scatter([d1[c] / 1000], [g1[c]], s=50, facecolors=SURFACE,
                       edgecolors=ORANGE, linewidths=1.6, marker="s", zorder=3)
            ax.scatter([d2[c] / 1000], [g2[c]], s=60, c=ORANGE, marker="s",
                       edgecolors=SURFACE, linewidths=1.2, zorder=4)
            pts.append((d2[c] / 1000, g2[c], name))
        for c, name in NEW.items():
            if c not in g2.index:
                continue
            ax.scatter([d2[c] / 1000], [g2[c]], s=60, c=AQUA, marker="^",
                       edgecolors=SURFACE, linewidths=1.2, zorder=4)
            pts.append((d2[c] / 1000, g2[c], name))
        ax.set_xlim(0, 6)
        ax.set_ylim(-0.8, 0.8)
        label_all(ax, pts)
        ax.set_title(f"{p}, network that never saw the station", loc="left",
                     fontsize=11, color=INK)
        ax.set_xlabel("distance to the nearest training station, 1000 km")
    axes[0].set_ylabel("share of PyIRI's error removed")
    handles = [
        plt.Line2D([], [], ls="", marker="s", markerfacecolor=SURFACE,
                   markeredgecolor=ORANGE, markersize=8, label="original high-latitude "
                   "station, before high-latitude stations were added"),
        plt.Line2D([], [], ls="", marker="s", color=ORANGE, markersize=8,
                   label="same station, after (arrow joins the two)"),
        plt.Line2D([], [], ls="", marker="^", color=AQUA, markersize=8,
                   label="added high-latitude station, scored when held out"),
        plt.Line2D([], [], ls="", marker="o", color=MUTED, markersize=6,
                   label="mid-latitude station, after"),
        plt.Line2D([], [], color=BLUE, lw=2, label="mid-latitude trend from the "
                   "earlier analysis, with its 95% interval"),
        plt.Line2D([], [], color=INK_2, lw=1, label="zero: PyIRI as shipped")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.88),
               ncol=2, frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle("E014: do nearby high-latitude training stations help the network "
                 "at high-latitude stations it never saw?\nmedian of 3 seeds, all "
                 "test hours of 2014 and 2019",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.1, top=0.7, wspace=0.08)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
