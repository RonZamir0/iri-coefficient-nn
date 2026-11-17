"""Figure for E007: share of PyIRI's MSE removed against driver window length.

One faint line per scored station across the four windows, the share of rung
0's MSE removed on the year test, median over seeds. The bold line is the
median over stations of those values. Dashed lines mark rung 2 and rung 3 on
the same station-hours. Top panel foF2, the deciding parameter; bottom hmF2.

    PYTHONPATH=src python3 scripts/e007_figure.py --e007 data/e007 \
        --out brain/experiments/E007_driver_window.png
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
ARMS = ("W0", "W1", "W2", "W3")
LABEL = ("latest only", "1 day", "2 days", "3 days")
MIN_SCORED = 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e007", default="data/e007")
    ap.add_argument("--out", default="brain/experiments/E007_driver_window.png")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.e007, "per_station.csv"))
    df = df[(df.years == "all") & (df.n >= MIN_SCORED)]
    verdict = json.load(open(os.path.join(args.e007, "summary.json")))["verdict"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), facecolor=SURFACE)
    x = np.arange(len(ARMS))
    for ax, p in zip(axes, ("foF2", "hmF2")):
        d = df[df.param == p].pivot_table(index=["station", "seed"], columns="model",
                                          values="rmse")
        d.columns = [str(c) for c in d.columns]
        share = pd.DataFrame({a: (1 - (d[a] / d["0"]) ** 2).unstack("seed")
                              .median(axis=1) for a in list(ARMS) + ["2", "3"]})

        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK_2, linewidth=1)
        for _, row in share.iterrows():
            ax.plot(x, row[list(ARMS)].to_numpy(), color=BLUE_LIGHT, linewidth=0.8,
                    alpha=0.7, zorder=2)
        med = share[list(ARMS)].median().to_numpy()
        ax.plot(x, med, color=BLUE, linewidth=2.5, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=4,
                label="median over stations")
        for xi, m in zip(x, med):
            ax.text(xi, m + 0.025, f"{m:.2f}", color=INK, fontsize=9, ha="center",
                    va="bottom", zorder=5)
        for rung, ls in (("3", (0, (4, 3))), ("2", (0, (1, 2)))):
            r = float(share[rung].median())
            ax.hlines(r, -0.3, x[-1] + 0.1, color=INK_2, linewidth=1.1,
                      linestyles=ls, zorder=3)
            ax.text(x[-1] + 0.15, r, f"rung {rung}", color=INK_2, fontsize=8.5,
                    va="center")
        ax.set_xticks(x, LABEL)
        ax.set_xlim(-0.3, len(ARMS) - 0.25)
        ax.set_xlabel("driver window", color=INK_2)
        ax.set_ylabel(f"share of PyIRI's {p} MSE removed", color=INK_2)
        v = verdict[f"{p} all"]
        ax.set_title(f"{p}: 3 days beats latest at {v['counts']['W3 beats W0']}\n"
                     f"stations by seed; rule: {v['outcome']}", loc="left",
                     color=INK, fontsize=10.5)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.suptitle("E007: driver history, year test 2014 and 2019, one faint line "
                 "per station, median of 3 seeds", x=0.01, ha="left", color=INK,
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
