"""Figure for E005: per-station test RMSE of the network against rung 2.

One dot per scored station, the change in RMSE of the network relative to
rung 2 (the per-station offset, the bar) on the year test, 2014 and 2019.
The dot is the median over seeds, the bar spans the seeds. Below zero the
network beats rung 2. Stations are placed by geographic latitude, which the
network never sees. Top panel foF2, the deciding parameter; bottom hmF2.

    PYTHONPATH=src python3 scripts/e005_figure.py --e005 data/e005 \
        --out brain/experiments/E005_first_network.png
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
BLUE, BLUE_LIGHT = "#2a78d6", "#9ec5f4"
MIN_SCORED = 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e005", default="data/e005")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--out", default="brain/experiments/E005_first_network.png")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.e005, "per_station.csv"))
    df = df[(df.years == "all") & (df.n >= MIN_SCORED)]
    verdict = json.load(open(os.path.join(args.e005, "summary.json")))["verdict"]
    lat = {s["ursi"]: s["lat"] for s in json.load(open(args.stations))
           if s.get("lat") is not None}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.4), sharex=True, facecolor=SURFACE)
    for ax, p in zip(axes, ("foF2", "hmF2")):
        d = df[df.param == p].pivot_table(index=["station", "seed"], columns="model",
                                          values="rmse")
        d.columns = [str(c) for c in d.columns]
        pct = (100 * (d["net"] / d["2"] - 1)).unstack("seed")
        seeds = list(pct.columns)
        mid, lo, hi = pct.median(axis=1), pct.min(axis=1), pct.max(axis=1)
        x = np.array([lat[s] for s in pct.index])
        wins = [int((pct[s] < 0).sum()) for s in seeds]
        n = len(pct)

        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK_2, linewidth=1)
        ax.vlines(x, lo, hi, color=BLUE_LIGHT, linewidth=2)
        ax.scatter(x, mid, s=40, color=BLUE, edgecolors=SURFACE, linewidths=1.5,
                   zorder=3, label="station, median of seeds (bar: seed range)")
        ax.set_ylabel(f"{p} test RMSE vs rung 2 (%)", color=INK_2)
        ax.text(0.01, 0.04, "network better", transform=ax.transAxes, color=INK_2,
                fontsize=8.5, va="bottom")
        ax.text(0.01, 0.96, "rung 2 better", transform=ax.transAxes, color=INK_2,
                fontsize=8.5, va="top")
        ax.set_title(f"{p}: network beats rung 2 at {', '.join(map(str, wins))} of {n} "
                     f"stations (seeds {', '.join(map(str, seeds))}); rule: "
                     f"{verdict[p]}", loc="left", color=INK, fontsize=10.5)
    axes[0].legend(loc="lower center", frameon=False, fontsize=8.5, labelcolor=INK_2)
    axes[1].set_xlabel("station geographic latitude (deg), not a network input",
                       color=INK_2)
    fig.suptitle("E005: first network against the per-station offset, year test "
                 "2014 and 2019", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
