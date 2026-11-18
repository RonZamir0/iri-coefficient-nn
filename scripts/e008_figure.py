"""Figure for E008: share of PyIRI's MSE removed, by activity class.

For each class, the median over stations of the share of rung 0's MSE removed,
for arm D (all drivers), arm NG (no Kp, Dst or AE) and rung 3 (per-station and
local-time offset). Network dots are the median of the 3 seeds' values; the
whisker is the 95% interval from resampling events or months for that median
seed. Quiet and G1 come from the year split's networks, Dst storms from the
storm split's, so the Dst column is read from different networks.

    PYTHONPATH=src python3 scripts/e008_figure.py --e008 data/e008 \
        --out brain/experiments/E008_activity_classes.png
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
BLUE, ORANGE = "#2a78d6", "#eb6834"
CLASSES = (("year", "quiet", "quiet\n(year test)"), ("year", "G1", "G1 storms\n(year test)"),
           ("storm", "Dst", "Dst <= -100\n(storm test)"))
MIN_N = {"year": 100, "storm": 50}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e008", default="data/e008")
    ap.add_argument("--out", default="brain/experiments/E008_activity_classes.png")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.e008, "per_station.csv"))
    df = df[df.years == "all"]
    js = json.load(open(os.path.join(args.e008, "summary.json")))
    boots, summ, verdict = js["bootstrap"], js["summary"], js["verdict"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), facecolor=SURFACE)
    x = np.arange(len(CLASSES))
    for ax, p in zip(axes, ("foF2", "hmF2")):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK_2, linewidth=1)
        ax.axvline(1.5, color=GRID, linewidth=1.2)
        for arm, color, dx in (("D", BLUE, -0.12), ("NG", ORANGE, 0.12)):
            for xi, (axis, cname, _) in zip(x, CLASSES):
                shares = [summ[f"{axis} seed {s} {p} {cname} all"][arm]["share_rung0"]
                          for s in (0, 1, 2)]
                mid = int(np.argsort(shares)[1])
                lo, hi = boots[f"{axis} seed {mid} {p} {cname} {arm}"]["ci"]
                ax.vlines(xi + dx, lo, hi, color=color, linewidth=2, zorder=3)
                ax.plot(xi + dx, shares[mid], "o", color=color, markersize=9,
                        markeredgecolor=SURFACE, markeredgewidth=2, zorder=4,
                        label={"D": "network, all drivers",
                               "NG": "network, F10.7 and day of year only"}[arm] if xi == 0 else None)
                ax.text(xi + dx + 0.06, shares[mid], f"{shares[mid]:.2f}", color=INK,
                        fontsize=8.5, va="center", ha="left", zorder=5)
        for xi, (axis, cname, _) in zip(x, CLASSES):
            d = df[(df.split == axis) & (df["class"] == cname) & (df.param == p)
                   & (df.seed == 0) & (df.n >= MIN_N[axis])]
            r = d.pivot_table(index="station", columns="model", values="rmse")
            r3 = float(np.median(1 - (r["3"] / r["0"]) ** 2))
            ax.hlines(r3, xi - 0.3, xi + 0.3, color=INK_2, linewidth=1.2,
                      linestyles=(0, (4, 3)), zorder=2,
                      label="PyIRI + offset per station and local time" if xi == 0 else None)
        ax.set_xticks(x, [c[2] for c in CLASSES])
        ax.set_xlim(-0.6, len(CLASSES) - 0.35)
        ax.set_ylabel(f"share of PyIRI's {p} MSE removed", color=INK_2)
        h1 = verdict[f"H1 {p} D"]
        h2 = verdict[f"H2 {p}"]
        ax.set_title(f"{p}: G1 vs quiet, {h1['outcome']}\nDst storms beat PyIRI: "
                     f"{h2['outcome']}", loc="left", color=INK, fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.905),
               ncol=len(labels), frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.suptitle("E008: how much of PyIRI's error the network removes, by space-weather "
                 "activity\nmedian station, median of 3 seeds, 95% intervals over "
                 "events or months", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
