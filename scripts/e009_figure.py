"""Figure for E009: each storm network against PyIRI, in its own field.

One dot per station: PyIRI's RMSE on the held-out storms (x) against the
network's (y), the median of 3 seeds. Below the diagonal the network is better.
Left, E009's network that treats G1 events as storms, on its 58 held-out G1
storms; right, E008's network that treats Dst storms as storms, on its 8
held-out Dst storms. The panels are side by side for observation; their
networks differ in training hours as well as in storm definition, so they are
not compared.

    PYTHONPATH=src python3 scripts/e009_figure.py --e009 data/e009 --e008 data/e008 \
        --out brain/experiments/E009_g1_storms.png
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
MIN_N = 50
ARMS = (("D", "network, all drivers", "all drivers", BLUE),
        ("NG", "network, F10.7 and day of year only", "F10.7 and day of year", ORANGE))
UNITS = {"foF2": "MHz", "hmF2": "km"}


def per_station(df: pd.DataFrame, p: str) -> pd.DataFrame:
    d = df[(df.param == p) & (df.n >= MIN_N)]
    return d.pivot_table(index="station", columns="model", values="rmse",
                         aggfunc="median")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e009", default="data/e009")
    ap.add_argument("--e008", default="data/e008")
    ap.add_argument("--out", default="brain/experiments/E009_g1_storms.png")
    args = ap.parse_args()

    g1 = pd.read_csv(os.path.join(args.e009, "per_station.csv"))
    e8 = pd.read_csv(os.path.join(args.e008, "per_station.csv"))
    dst = e8[(e8.split == "storm") & (e8["class"] == "Dst") & (e8.years == "all")]
    panels = (("G1 storms (Kp 5 or more), 58 held out", g1),
              ("Dst storms (Dst -100 nT or below), 8 held out", dst))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), facecolor=SURFACE)
    for row, p in enumerate(("foF2", "hmF2")):
        tabs = [per_station(df, p) for _, df in panels]
        hi = max(float(t[["0", "D", "NG"]].max().max()) for t in tabs) * 1.05
        lo = min(float(t[["0", "D", "NG"]].min().min()) for t in tabs) * 0.9
        for col, ((name, _), t) in enumerate(zip(panels, tabs)):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, zorder=1)
            ax.text(hi, hi, "same as PyIRI ", color=INK_2, fontsize=8.5, ha="right",
                    va="bottom", rotation=45, rotation_mode="anchor")
            lines = []
            for arm, label, short, color in ARMS:
                ax.scatter(t["0"], t[arm], s=40, color=color, edgecolor=SURFACE,
                           linewidth=1.2, zorder=3, label=label)
                better = int((t[arm] < t["0"]).sum())
                share = float(np.median(1 - (t[arm] / t["0"]) ** 2))
                lines.append(f"{short}: better at {better} of {len(t)},\n"
                             f"  removes {share:.2f} of PyIRI's error")
            ax.text(0.97, 0.04, "\n".join(lines), transform=ax.transAxes, color=INK,
                    fontsize=8.5, va="bottom", ha="right", linespacing=1.4)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xlabel(f"PyIRI's {p} RMSE, {UNITS[p]}", color=INK_2)
            ax.set_ylabel(f"network's {p} RMSE, {UNITS[p]}", color=INK_2)
            ax.set_title(f"{p}, {name}", loc="left", color=INK, fontsize=10.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.955),
               ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.suptitle("E009: each storm network against PyIRI on its own held-out storms\n"
                 "one dot per station, median of 3 seeds; below the line the network "
                 "is better; panels are not compared", x=0.01, ha="left", color=INK,
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
