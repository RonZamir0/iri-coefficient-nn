"""Figure for E006: how much of PyIRI's MSE each arm removes, per station.

One column of three markers per scored station: arm S (day-of-year only),
arm D (drivers only) and arm F (both), each the share of rung 0's MSE removed
on the year test, median over seeds. Stations are sorted by F. A dashed line
marks each arm's median over stations, the share_X of the record. Top panel
foF2, the deciding parameter; bottom hmF2.

    PYTHONPATH=src python3 scripts/e006_figure.py --e006 data/e006 \
        --out brain/experiments/E006_season_drivers.png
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

# Reference palette, light mode: first three categorical slots, validated
# all-pairs for E002. Aqua is under 3:1 on the surface, so the legend and the
# line labels carry identity.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
COLOR = {"F": "#2a78d6", "D": "#eb6834", "S": "#1baf7a"}
NAME = {"F": "F, drivers and day-of-year", "D": "D, drivers only",
        "S": "S, day-of-year only"}
MARKER = {"F": "o", "D": "s", "S": "^"}
MIN_SCORED = 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e006", default="data/e006")
    ap.add_argument("--out", default="brain/experiments/E006_season_drivers.png")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.e006, "per_station.csv"))
    df = df[(df.years == "all") & (df.n >= MIN_SCORED)]
    verdict = json.load(open(os.path.join(args.e006, "summary.json")))["verdict"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.6), facecolor=SURFACE)
    for ax, p in zip(axes, ("foF2", "hmF2")):
        d = df[df.param == p].pivot_table(index=["station", "seed"], columns="model",
                                          values="rmse")
        d.columns = [str(c) for c in d.columns]
        share = {a: (1 - (d[a] / d["0"]) ** 2).unstack("seed").median(axis=1)
                 for a in ("S", "D", "F")}
        order = share["F"].sort_values().index
        x = np.arange(order.size)

        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK_2, linewidth=1)
        meds = {}
        for a in ("S", "D", "F"):
            y = share[a].loc[order].to_numpy()
            ax.scatter(x, y, s=34, marker=MARKER[a], color=COLOR[a],
                       edgecolors=SURFACE, linewidths=1, zorder=3, label=NAME[a])
            meds[a] = float(np.median(y))
            ax.hlines(meds[a], -1, order.size - 0.5, color=COLOR[a], linewidth=1.2,
                      linestyles=(0, (4, 3)), zorder=2)
        # labels right of the lines, nudged apart so close medians stay legible
        lo, hi = ax.get_ylim()
        gap, placed = 0.06 * (hi - lo), []
        for a in sorted(meds, key=meds.get):
            y = meds[a] if not placed else max(meds[a], placed[-1] + gap)
            placed.append(y)
            ax.text(order.size + 0.2, y, f"{a} median {meds[a]:.2f}", color=INK_2,
                    fontsize=8.5, va="center")
        ax.set_xlim(-1, order.size + 7)
        ax.set_xticks([])
        ax.set_ylabel(f"share of PyIRI's {p} MSE removed", color=INK_2)
        v = verdict[f"{p} all"]
        ax.set_title(f"{p}: drivers alone keep R_D = {v['R_D']:.2f} of the full gain "
                     f"({v['size']}); day-of-year alone R_S = {v['R_S']:.2f}",
                     loc="left", color=INK, fontsize=10.5)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2)
    axes[1].set_xlabel("stations, sorted by arm F's share", color=INK_2)
    fig.suptitle("E006: seasonal against driver skill, year test 2014 and 2019, "
                 "median of 3 seeds", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
