"""Figure for E011: how much driver history helps during storms.

Small multiples. Rows are foF2 and hmF2; columns are all held-out G1 storm
hours, then the three storm phases (before the Kp peak, the first day after
it, and recovery, 24 to 72 h after). In each panel, x is the days of driver
history the network sees and y is the median over stations of the share of
PyIRI's error the network removes. Faint dots are the 3 seeds, the line joins
their medians. Each panel notes how many stations 3 days beats 1 day at, by
seed.

    PYTHONPATH=src python3 scripts/e011_figure.py --e011 data/e011 \
        --out brain/experiments/E011_storm_window.png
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

# Reference palette, light mode, as in e002_figure.py; categorical slot 1.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE = "#2a78d6"
MIN_N = 50
ARMS = ("W0", "W1", "W2", "W3")
DAYS = {"W0": 0, "W1": 1, "W2": 2, "W3": 3}
PHASES = (("all", "all storm hours"), ("before", "24 h before the Kp peak"),
          ("day1", "first day after the peak"), ("recovery", "24 to 72 h after the peak"))
PARAMS = (("foF2", "foF2"), ("hmF2", "hmF2"))


def shares(df: pd.DataFrame, p: str, ph: str) -> pd.DataFrame:
    """Median-over-stations share of rung 0's MSE removed, by seed and arm."""
    d = df[(df.param == p) & (df.phase == ph) & (df.n >= MIN_N)]
    t = d.pivot_table(index=["seed", "station"], columns="model", values="rmse")
    out = {a: (1 - (t[a] / t["0"]) ** 2).groupby("seed").median() for a in ARMS}
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e011", default="data/e011")
    ap.add_argument("--out", default="brain/experiments/E011_storm_window.png")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.e011, "per_station.csv"))
    verdict = json.load(open(os.path.join(args.e011, "summary.json")))["verdict"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.4), facecolor=SURFACE, sharex=True)
    for r, (p, pname) in enumerate(PARAMS):
        tabs = {ph: shares(df, p, ph) for ph, _ in PHASES}
        lo = min(float(t.min().min()) for t in tabs.values())
        hi = max(float(t.max().max()) for t in tabs.values())
        pad = 0.08 * (hi - lo)
        for c, (ph, title) in enumerate(PHASES):
            ax = axes[r][c]
            t = tabs[ph]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(True, axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            x = np.array([DAYS[a] for a in ARMS])
            for _, row in t.iterrows():
                ax.scatter(x, row[list(ARMS)].to_numpy(), s=22, color=BLUE, alpha=0.35,
                           edgecolor="none", zorder=2)
            med = t[list(ARMS)].median()
            ax.plot(x, med.to_numpy(), color=BLUE, linewidth=2, zorder=3)
            ax.scatter(x, med.to_numpy(), s=64, color=BLUE, edgecolor=SURFACE,
                       linewidth=2, zorder=4)
            ax.set_ylim(lo - pad, hi + 2.2 * pad)
            ax.set_xticks(list(DAYS.values()))
            ax.set_xticklabels(["latest\nonly", "1 day", "2 days", "3 days"])
            v = verdict.get(f"{p} {ph}")
            if v:
                note = (f"3 days beats 1 day at\n{', '.join(map(str, v['W3 beats W1']))} "
                        f"of {v['n']} stations (seeds)")
                ax.text(0.03, 0.97, note, transform=ax.transAxes, color=INK, fontsize=8.5,
                        va="top", ha="left")
            if r == 0:
                ax.set_title(title, color=INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{pname}: median share of\nPyIRI's error removed")
    fig.suptitle("Driver history during storms: 58 held-out G1 storms (Kp 5 or more), "
                 "network trained outside them", color=INK, fontsize=12, x=0.01,
                 ha="left")
    fig.text(0.01, 0.005, "Each faint dot is one training seed; the line joins their "
             "medians. Share is 1 - (network RMSE / PyIRI RMSE)^2 per station, then the "
             "median over stations with 50 or more hours.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
