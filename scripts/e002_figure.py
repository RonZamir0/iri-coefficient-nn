"""Figure for E002: how PyIRI's foF2 error correlates with distance between stations.

Top panel: every station pair, the binned mean, the fitted r = c + a exp(-d / L)
and the co-located instrument pairs. Bottom panel: the fitted L against the
gate's decision bands, on the same distance axis.

    PYTHONPATH=src python3 scripts/e002_figure.py --e002 data/e002 \
        --out brain/experiments/E002_short_range.png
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
# all-pairs. Aqua is under 3:1 on the surface, so its marks carry labels.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, BLUE_LIGHT, ORANGE, AQUA = "#2a78d6", "#9ec5f4", "#eb6834", "#1baf7a"
EDGES = [20, 250, 500, 1000, 2000, 3000, 5000, 10000, 20100]
CUTS = (460.0, 1450.0)
MIN_HOURS = 500
XLIM = (1.0, 20100.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e002", default="data/e002")
    ap.add_argument("--out", default="brain/experiments/E002_short_range.png")
    args = ap.parse_args()

    pairs = pd.read_csv(os.path.join(args.e002, "pairs_foF2.csv"))
    fit = json.load(open(os.path.join(args.e002, "summary.json")))["decorrelation"]["foF2 residual"]
    c, a, L = fit["c"], fit["a"], fit["L"]
    lo_ci, hi_ci = fit["L_ci"]

    good = (pairs.hours >= MIN_HOURS) & pairs.r_resid.notna()
    apart = good & (pairs.km > 20)
    coloc = good & (pairs.km <= 20)
    d, r = pairs.km[apart].values, pairs.r_resid[apart].values

    centers, means = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        b = (d >= lo) & (d < hi)
        if b.any():
            centers.append(np.sqrt(lo * hi))
            means.append(r[b].mean())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True,
                                 gridspec_kw={"height_ratios": [4.2, 1]},
                                 facecolor=SURFACE)
    for axis in (ax, bx):
        axis.set_facecolor(SURFACE)
        axis.set_xscale("log")
        axis.set_xlim(*XLIM)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    # Top: correlation against distance
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axhline(1, color=MUTED, linewidth=0.8)
    ax.text(1.3, 1.015, "perfect correlation", color=INK_2, fontsize=8.5, va="bottom")
    ax.scatter(d, r, s=9, color=BLUE_LIGHT, linewidths=0, label="station pair")
    xs = np.logspace(np.log10(20), np.log10(20000), 300)
    ax.plot(xs, c + a * np.exp(-xs / L), color=ORANGE, linewidth=2,
            label=f"fit, r = c + a exp(-d / L), L = {L:,.0f} km")
    ax.plot(centers, means, color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2, label="mean in distance bin")
    ax.axhline(c, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(25, c + 0.02, f"floor c = {c:.2f}", color=INK_2, va="bottom", fontsize=9)
    if c + a > 1:
        cross = -L * np.log((1 - c) / a)
        ax.text(150, 1.13, f"the fit passes 1 below {cross:,.0f} km; the bin means\n"
                "are the evidence at short range", color=INK_2, fontsize=8.5, va="top")
    ax.scatter(pairs.km[coloc], pairs.r_resid[coloc], s=70, marker="D",
               color=AQUA, edgecolors=SURFACE, linewidths=2, zorder=5,
               label="co-located instruments")
    for _, p in pairs[coloc].iterrows():
        site = {"MA155": "Moscow", "WI937": "Wallops Island"}.get(p.a, p.a)
        ax.annotate(f"{site}\n{p.a} and {p.b}, r {p.r_resid:.2f}",
                    (p.km, p.r_resid), xytext=(10, -4), textcoords="offset points",
                    color=INK_2, fontsize=8.5, va="top")
    ax.set_ylim(-0.45, 1.15)
    ax.set_ylabel("correlation of PyIRI foF2 error")
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("PyIRI's foF2 error is shared between stations up to about 2,000 km apart",
                 loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.02, f"E002: {int(apart.sum())} station pairs from 46 ionosondes, hourly, "
            f"2015. Pairs with fewer than {MIN_HOURS} common hours are left out.",
            transform=ax.transAxes, color=INK_2, fontsize=9)

    # Bottom: L against the decision bands
    bands = [(XLIM[0], CUTS[0], "refuted"), (CUTS[0], CUTS[1], "marginal"),
             (CUTS[1], XLIM[1], "proceed")]
    for (lo, hi, name), shade in zip(bands, ("#efeeea", "#e3e2dc", "#d6d5ce")):
        bx.axvspan(lo, hi, color=shade, linewidth=0)
        bx.text(np.sqrt(lo * hi) if name != "refuted" else 100, 0.78, name,
                ha="center", va="center", color=INK_2, fontsize=9)
    for cut in CUTS:
        bx.axvline(cut, color=SURFACE, linewidth=2)
    bx.errorbar([L], [0.35], xerr=[[L - lo_ci], [hi_ci - L]], fmt="o", color=ORANGE,
                markersize=7, markeredgecolor=SURFACE, markeredgewidth=2,
                elinewidth=2, capsize=0)
    bx.text(hi_ci * 1.12, 0.35, f"L = {L:,.0f} km (95% {lo_ci:,.0f} to {hi_ci:,.0f})",
            va="center", color=INK, fontsize=9)
    bx.set_ylim(0, 1)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.set_ylabel("gate on\nlength L", rotation=0, ha="right", va="center", color=INK_2)
    bx.set_xlabel("distance between stations, km (log scale)")
    ticks = [1, 10, 100, 460, 1450, 5000, 20000]
    bx.set_xticks(ticks)
    bx.set_xticklabels([f"{t:,}" for t in ticks])

    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
