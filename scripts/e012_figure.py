"""Figure for E012: latitude regime against distance in E010's transfer.

One marker per station, all test hours of 2014 and 2019: the share of PyIRI's
MSE the network removes (median of 3 seeds) against the distance to the
nearest station in the other folds. Blue circles are mid-latitude stations,
with their least-squares line and its 95% prediction interval for a new
station, the band H2 is judged against. Orange squares are high-latitude
stations (quasi-dipole latitude 60 or more), aqua triangles low (below 20),
each named, as is Port Stanley, the one
mid-latitude station beyond 3,000 km. Columns: the network that never saw the station, then the one
trained on all 49 as a check. Rows foF2 and hmF2.

    PYTHONPATH=src python3 scripts/e012_figure.py --e012 data/e012 \
        --out brain/experiments/E012_latitude_regime.png
"""
from __future__ import annotations

import argparse
import importlib.util
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402
from scipy.stats import spearmanr                        # noqa: E402

# Reference palette, light mode, as in e010_figure.py. Aqua sits below 3:1
# against the surface, so every low and high station is also named.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BANDS = (("mid", "mid latitude (20 to 60 degrees)", "#2a78d6", "o"),
         ("high", "high latitude (60 degrees or more)", "#eb6834", "s"),
         ("low", "low latitude (below 20 degrees)", "#1baf7a", "^"))
NAMES = {"PSJ5J": "Port Stanley", "JB57N": "Jang Bogo", "TR170": "Tromso", "GA762": "Gakona",
         "HA419": "Hainan", "JI91J": "Jicamarca", "FZA0M": "Fortaleza",
         "SAA0K": "Sao Luis"}
# Sao Luis and Fortaleza share a distance, so one label goes above, one below.
OFFSET = {"SAA0K": (7, 4), "FZA0M": (7, -11)}
COLS = (("g", "network that never saw the station"),
        ("g_seen", "network trained on all 49 stations"))

_spec = importlib.util.spec_from_file_location(
    "e012", os.path.join(os.path.dirname(__file__), "e012_latitude_regime.py"))
e012 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e012)


def panel(ax, t, col, title):
    mid = t[t.band == "mid"]
    a, b, interval = e012.line_fit(mid.d.to_numpy() / 1000, mid[col].to_numpy())
    x = np.linspace(0, 6, 200)
    lo, hi = interval(x)
    ax.fill_between(x, lo, hi, color="#2a78d6", alpha=0.10, lw=0)
    ax.plot(x, a + b * x, color="#2a78d6", lw=2)
    ax.axhline(0, color=INK_2, lw=1)
    for band, _, color, marker in BANDS:
        s = t[t.band == band]
        ax.scatter(s.d / 1000, s[col], s=46 if band == "mid" else 64, c=color,
                   marker=marker, edgecolors=SURFACE, linewidths=1.2, zorder=3)
        for code, r in s.iterrows():
            if band == "mid" and code != "PSJ5J":
                continue
            ax.annotate(NAMES.get(code, code), (r.d / 1000, r[col]),
                        xytext=OFFSET.get(code, (7, -3)), textcoords="offset points",
                        fontsize=9, color=INK_2)
    rho, p = spearmanr(mid.d, mid[col])
    ax.set_title(f"{title}\nmid latitudes: Spearman of share with distance "
                 f"{rho:+.2f}, p {p:.3f}", loc="left", fontsize=10.5, color=INK)
    ax.set_xlim(0, 6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e012", default="data/e012")
    ap.add_argument("--out", default="brain/experiments/E012_latitude_regime.png")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.e012, "per_station.csv"))
    df = df[df["class"] == "all"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2,
                         "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, facecolor=SURFACE)
    for i, p in enumerate(("foF2", "hmF2")):
        t = df[df.param == p].set_index("station")
        for j, (col, label) in enumerate(COLS):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            panel(ax, t, col, f"{p}, {label}")
        lims = [min(ax.get_ylim()[0] for ax in axes[i]),
                max(ax.get_ylim()[1] for ax in axes[i])]
        for ax in axes[i]:
            ax.set_ylim(lims)
        axes[i, 0].set_ylabel(f"share of PyIRI's {p} error removed")
    for ax in axes[1]:
        ax.set_xlabel("distance to the nearest training station, 1000 km")
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markersize=8, label=l)
               for _, l, c, m in BANDS]
    handles += [plt.Line2D([], [], color="#2a78d6", lw=2,
                           label="mid-latitude least-squares line"),
                plt.matplotlib.patches.Patch(color="#2a78d6", alpha=0.10, lw=0,
                                             label="its 95% interval for a new station"),
                plt.Line2D([], [], color=INK_2, lw=1, label="zero: PyIRI as shipped")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.945),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle("E012: do high- and low-latitude stations gain less than their "
                 "distance predicts?\none marker per station, median of 3 seeds, "
                 "all test hours of 2014 and 2019",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
