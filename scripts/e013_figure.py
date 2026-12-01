"""Figure for E013: which geomagnetic index carries the storm skill.

The storm skill is what Kp, Dst and AE add together: the share of PyIRI's MSE
removed by the network with all drivers minus that of the network with F10.7
and day of year only, on the 58 held-out G1 storms. Top row: the fraction of
that skill a network keeps with one index alone (R). Bottom row: the
fraction kept with all drivers but one index (L). One small dot per seed, a
large marker for the median of 3 seeds, by storm phase. Columns foF2 and
hmF2. The dashed lines in the top row are the rule's cut points, 0.8 and 0.5.

    PYTHONPATH=src python3 scripts/e013_figure.py --e013 data/e013 \
        --out brain/experiments/E013_index_ablation.png
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402

# Reference palette, light mode, as in e012_figure.py. Aqua sits below 3:1
# against the surface, so each index also has its own marker.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
INDICES = (("Kp", "#2a78d6", "o"), ("Dst", "#eb6834", "s"), ("AE", "#1baf7a", "^"))
PHASES = (("all", "all storm hours"), ("before", "day before\nthe Kp peak"),
          ("day1", "first day\nafter the peak"), ("recovery", "recovery,\n24 to 72 h"))
ROWS = (("R", "kept with this index alone"), ("L", "kept with all drivers\nbut this index"))
SEEDS = (0, 1, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e013", default="data/e013")
    ap.add_argument("--out", default="brain/experiments/E013_index_ablation.png")
    args = ap.parse_args()
    ratios = json.load(open(os.path.join(args.e013, "summary.json")))["ratios"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2,
                         "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True,
                             facecolor=SURFACE)
    x0 = np.arange(len(PHASES))
    for j, p in enumerate(("foF2", "hmF2")):
        for i, (q, qlabel) in enumerate(ROWS):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.axhline(1, color=INK_2, lw=1)
            ax.axhline(0, color=INK_2, lw=1)
            if q == "R":
                for cut in (0.8, 0.5):
                    ax.axhline(cut, color=MUTED, lw=1, ls=(0, (4, 3)))
            for k, (name, color, marker) in enumerate(INDICES):
                x = x0 + (k - 1) * 0.22
                vals = np.array([[ratios[f"seed {s} {p} {ph}"][f"{q}_{name}"]
                                  for s in SEEDS] for ph, _ in PHASES])
                for xi, v in zip(x, vals):
                    ax.plot([xi, xi], [v.min(), v.max()], color=color, lw=2,
                            alpha=0.5, solid_capstyle="round")
                ax.scatter(np.repeat(x, len(SEEDS)), vals.ravel(), s=14, c=color,
                           marker=marker, alpha=0.6, lw=0)
                ax.scatter(x, np.median(vals, axis=1), s=70, c=color, marker=marker,
                           edgecolors=SURFACE, linewidths=1.2, zorder=3)
            ax.set_title(f"{p}, {qlabel.replace(chr(10), ' ')}", loc="left",
                         fontsize=11, color=INK)
            if j == 0:
                ax.set_ylabel(f"fraction of the storm skill\n{qlabel}")
    for ax in axes[0]:
        ax.text(3.45, 0.8, "0.8", color=MUTED, fontsize=8, va="bottom", ha="right")
        ax.text(3.45, 0.5, "0.5", color=MUTED, fontsize=8, va="bottom", ha="right")
    for ax in axes[1]:
        ax.set_xticks(x0, [label for _, label in PHASES], fontsize=9)
    axes[0, 0].set_ylim(-0.1, 1.45)
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markersize=8, label=n)
               for n, c, m in INDICES]
    handles += [plt.Line2D([], [], ls="", marker="o", color=MUTED, markersize=4,
                           label="one seed; large marker, median of 3")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.925),
               ncol=4, frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle("E013: how much of the storm skill each geomagnetic index carries\n"
                 "1 is all the skill Kp, Dst and AE add together over F10.7 and day "
                 "of year, on 58 held-out G1 storms",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
