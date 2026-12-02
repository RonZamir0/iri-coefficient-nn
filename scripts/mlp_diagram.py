"""Schematic of the network: D12's 61 inputs, two hidden layers of 64, 162 outputs.

A simplified drawing of e005_first_network.Net as used from E008 on: the input
groups, a few nodes per layer, the total weight count, and the result at a
station. Blue is learned, as in pipeline_diagram.py.

    python3 scripts/mlp_diagram.py notes/mlp.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d3"
TRAINED, TRAINED_EDGE = "#cde2fb", "#2a78d6"
DATA, DATA_EDGE = "#ffffff", "#52514e"

INPUTS = (("F10.7: today, yesterday,\n81-day mean", 3), ("Kp: last 8 three-hour blocks", 8),
          ("Dst: last 24 hours", 24), ("log(1 + AE): last 24 hours", 24),
          ("day of year: sine, cosine", 2))
N_IN, HIDDEN, N_OUT = 61, 64, 162

fig = plt.figure(figsize=(15, 7.1), facecolor=SURFACE)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 150)
ax.set_ylim(0, 71)
ax.axis("off")


def rbox(x, y, w, h, fc, ec, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, zorder=2))


def column(x, ys):
    for y in ys:
        ax.add_patch(Circle((x, y), 1.5, fc=TRAINED, ec=TRAINED_EDGE, lw=1.5, zorder=3))


def node_ys(top, bottom, k):
    """k nodes from the top and k from the bottom, and the gap's middle."""
    step = (top - bottom) / (2 * k + 1)
    upper = [top - i * step for i in range(k)]
    lower = [bottom + i * step for i in range(k)][::-1]
    return upper + lower, (upper[-1] + lower[0]) / 2


def links(xa, ya, xb, yb):
    for a in ya:
        for b in yb:
            ax.plot([xa, xb], [a, b], color=GRID, lw=0.8, zorder=1)



# input groups
xin, win = 2, 24
gy, gh = [58, 48, 37, 26, 16], [7.5, 6, 6, 6, 6]
for (label, n), y, h in zip(INPUTS, gy, gh):
    rbox(xin, y - h / 2, win, h, DATA, DATA_EDGE, lw=1.3)
    ax.text(xin + 1, y, label, fontsize=9, color=INK_2, va="center", linespacing=1.3)
    ax.text(xin + win - 0.8, y, str(n), fontsize=11, color=INK, weight="bold",
            va="center", ha="right")

# layers
x1, x2, x3 = 48, 70, 92
h_ys, h_mid = node_ys(60, 14, 2)
o1_ys, o1_mid = node_ys(60, 41, 1)
o2_ys, o2_mid = node_ys(33, 14, 1)
for a in gy:
    for b in h_ys:
        ax.plot([xin + win + 0.3, x1], [a, b], color=GRID, lw=0.8, zorder=1)
links(x1, h_ys, x2, h_ys)
links(x2, h_ys, x3, o1_ys + o2_ys)
for x in (x1, x2):
    column(x, h_ys)
    ax.text(x, h_mid, "⋮", fontsize=18, color=INK_2, ha="center", va="center")
column(x3, o1_ys + o2_ys)
for m in (o1_mid, o2_mid):
    ax.text(x3, m, "⋮", fontsize=16, color=INK_2, ha="center", va="center")

for x, title, sub in ((xin + win / 2, "Input", f"{N_IN} values, standardized"),
                      (x1, "Hidden 1", f"{HIDDEN} units, GELU"),
                      (x2, "Hidden 2", f"{HIDDEN} units, GELU"),
                      (x3, "Output", f"{N_OUT} values, linear")):
    ax.text(x, 67, title, fontsize=11.5, color=INK, weight="bold", ha="center")
    ax.text(x, 64.6, sub, fontsize=9, color=INK_2, ha="center")

for y0, y1, lab in ((o1_ys[-1], o1_ys[0], "81 for foF2"), (o2_ys[-1], o2_ys[0], "81 for hmF2")):
    ax.plot([x3 + 2.5, x3 + 3.3, x3 + 3.3, x3 + 2.5], [y1, y1, y0, y0], color=INK_2, lw=1.2)
    ax.text(x3 + 4.1, (y0 + y1) / 2, lab, fontsize=9.5, color=INK, va="center")

rbox(20, 2.5, 66, 4.6, TRAINED, TRAINED_EDGE)
ax.text(53, 4.8, "18,658 trainable weights: the only learned part of the model",
        fontsize=10.5, color=INK, weight="bold", ha="center", va="center")

# result at the station
bx, bw, by, bh = 116, 32, 32, 10
rbox(bx, by, bw, bh, DATA, DATA_EDGE)
ax.text(bx + 1, by + bh - 1.2, "Result, per station", fontsize=10.5, color=INK,
        weight="bold", va="top")
ax.text(bx + 1, by + bh - 4.6, "foF2 and hmF2 correction\nfor each station",
        fontsize=9.5, color=INK_2, va="top", linespacing=1.4)
xj = bx - 4
for m in (o1_mid, o2_mid):
    ax.plot([x3 + 13, xj], [m, m], color=INK_2, lw=1.5, zorder=1)
ax.plot([xj, xj], [o2_mid, o1_mid], color=INK_2, lw=1.5, zorder=1)
ax.add_patch(FancyArrowPatch((xj, by + bh / 2), (bx - 0.5, by + bh / 2), arrowstyle="-|>",
                             mutation_scale=15, color=INK_2, lw=1.5, zorder=1,
                             shrinkA=0, shrinkB=2))

out = sys.argv[1] if len(sys.argv) > 1 else "notes/mlp.png"
fig.savefig(out, dpi=150, facecolor=SURFACE)
print("wrote", out)
