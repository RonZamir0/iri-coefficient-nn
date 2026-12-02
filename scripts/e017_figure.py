"""Figure for E017: the final model's scorecard on the test years 2023 and 2024.

Median share of PyIRI's error (MSE) removed across stations, per readout,
for foF2 and hmF2. Three markers per row: the final model at stations it
trained on, the network that never saw the station, and each station's own
average offset (the strongest simple correction scored at every row) for
reference. Rows with fewer than 5 scored stations are drawn hollow. Row
labels carry the stations scored, foF2 then hmF2. A value left of the axis
is drawn at its edge as a left-pointing triangle.

    PYTHONPATH=src python3 scripts/e017_figure.py --e017 data/e017 \
        --out brain/experiments/E017_scorecard.png
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402

# Reference palette, light mode, as in e012_figure.py.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
ROWS = [("all", "all test hours"), ("2023", "2023"), ("2024", "2024"),
        ("quiet", "quiet (no storm, Kp below 5)"), ("G1", "storms (Kp 5 or more)"),
        ("G1 before", "  day before the storm peak"), ("G1 day1", "  first day after the peak"),
        ("G1 recovery", "  1 to 3 days after the peak"),
        ("event 2024-05-11", "May 2024 storm alone"),
        ("F10.7 < 150", "solar flux below 150"), ("F10.7 150-200", "solar flux 150 to 200"),
        ("F10.7 >= 200", "solar flux 200 or more"),
        ("day", "day (8 to 16 local time)"), ("night", "night (20 to 4 local time)"),
        ("QD low", "low latitude (below 20 degrees)"), ("QD mid", "mid latitude"),
        ("QD high", "high latitude (60 degrees or more)"),
        ("QD polar cap", "polar cap (75 degrees or more)"),
        ("new, under 500 km", "new site, under 500 km"),
        ("new, 500-1500 km", "new site, 500 to 1,500 km"),
        ("new, over 1500 km", "new site, over 1,500 km")]
FEW = 5
XLIM = (-0.3, 0.7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e017", default="data/e017")
    ap.add_argument("--out", default="brain/experiments/E017_scorecard.png")
    args = ap.parse_args()
    s = json.load(open(os.path.join(args.e017, "summary.json")))
    assert not s["smoke"], "this summary is a smoke run"
    s = s["summary"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2,
                         "ytick.color": INK_2})
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), sharey=True, facecolor=SURFACE)
    clip = lambda x: (max(x, XLIM[0] + 0.012), "<" if x < XLIM[0] else None)  # noqa: E731

    def dot(ax, x, y, marker, **kw):
        x, edge = clip(x)
        ax.scatter(x, y, marker=edge or marker, **kw)

    count = lambda p, key: (s.get(f"{p} {key} seen") or s.get(f"{p} {key} new")  # noqa: E731
                            or {}).get("scored", 0)
    labels = [f"{text}  ({count('foF2', key)} / {count('hmF2', key)})" for key, text in ROWS]
    for ax, p in zip(axes, ("foF2", "hmF2")):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.axvline(0, color=INK_2, lw=1)
        for y, (key, text) in enumerate(ROWS):
            seen = s.get(f"{p} {key} seen", {})
            new = s.get(f"{p} {key} new", {})
            hollow = count(p, key) < FEW
            if seen.get("seen"):
                dot(ax, seen["2"]["share_rung0"], y, "D", s=36, c=MUTED, lw=0, zorder=2)
                dot(ax, seen["seen"]["share_rung0"], y, "o", s=70, zorder=4,
                    facecolors=SURFACE if hollow else BLUE, edgecolors=BLUE, linewidths=1.6)
            if new.get("new"):
                dot(ax, new["new"]["share_rung0"], y, "s", s=70, zorder=3,
                    facecolors=SURFACE if hollow else ORANGE, edgecolors=ORANGE,
                    linewidths=1.6)
        ax.set_xlim(*XLIM)
        ax.set_title(p, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("median share of PyIRI's error removed (0 = PyIRI as shipped)")
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D([], [], ls="", marker="o", color=BLUE, markersize=9,
                   label="final model, at stations it trained on"),
        plt.Line2D([], [], ls="", marker="s", color=ORANGE, markersize=9,
                   label="network that never saw the station"),
        plt.Line2D([], [], ls="", marker="D", color=MUTED, markersize=7,
                   label="each station's own average offset"),
        plt.Line2D([], [], ls="", marker="o", markerfacecolor=SURFACE,
                   markeredgecolor=INK_2, markersize=9,
                   label=f"hollow: fewer than {FEW} stations scored"),
        plt.Line2D([], [], ls="", marker="<", color=INK_2, markersize=7,
                   label="beyond the left edge")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=3,
               frameon=False, fontsize=9.5, labelcolor=INK_2)
    fig.suptitle("E017: the final model on the locked test years 2023 and 2024\n"
                 "stations scored in parentheses, foF2 / hmF2; years never used for "
                 "training or any choice", x=0.01, ha="left", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.07, top=0.84, wspace=0.06)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
