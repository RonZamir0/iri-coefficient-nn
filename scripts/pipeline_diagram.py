"""Diagram of the correction pipeline, from drivers to the final foF2.

One hour at one station: the drivers go through the network to 81 coefficient
adjustments, PyIRI's own magnetic coordinates and spherical harmonics turn
them into a correction at the station, and the correction is added to PyIRI's
foF2. Boxes are coloured by what is learned, what is PyIRI's own code and what
is fixed code written for this project. The numbers in it are E010's.

    python3 scripts/pipeline_diagram.py notes/pipeline.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
TRAINED, TRAINED_EDGE = "#cde2fb", "#2a78d6"     # learned
FIXED, FIXED_EDGE = "#ecebe7", "#8a8984"         # fixed, never trained
DATA, DATA_EDGE = "#ffffff", "#52514e"           # inputs and outputs
PYIRI, PYIRI_EDGE = "#e3f4ec", "#008300"         # PyIRI's own code, unchanged
TRAIN_LOOP = "#eb6834"

fig = plt.figure(figsize=(15, 9), facecolor=SURFACE)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 150)
ax.set_ylim(0, 90)
ax.axis("off")


def box(x, y, w, h, step, title, body, kind):
    fc, ec = {"trained": (TRAINED, TRAINED_EDGE), "fixed": (FIXED, FIXED_EDGE),
              "data": (DATA, DATA_EDGE), "pyiri": (PYIRI, PYIRI_EDGE)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=ec, lw=2.2 if kind == "pyiri" else 1.6,
                                zorder=2))
    if kind == "pyiri":
        ax.text(x + w + 0.2, y + h + 0.2, "from PyIRI", fontsize=8.5, color=SURFACE,
                weight="bold", ha="right", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.35", fc=PYIRI_EDGE, ec="none"))
    ax.text(x + 1.2, y + h - 1.5, f"{step}  {title}" if step else title, fontsize=11, color=INK,
            weight="bold", va="top", zorder=3)
    ax.text(x + 1.2, y + h - 5.6, body, fontsize=9, color=INK_2, va="top",
            linespacing=1.45, zorder=3)
    return (x, y, w, h)


def arrow(p, q, color=INK_2, style="-|>", ls="-", rad=0.0, label=None, lpos=0.5,
          loff=(0, 1.4)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, color=color,
                                 lw=1.6, ls=ls, connectionstyle=f"arc3,rad={rad}",
                                 zorder=1, shrinkA=2, shrinkB=2))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lpos, p[1] + (q[1] - p[1]) * lpos
        ax.text(mx + loff[0], my + loff[1], label, fontsize=8.5, color=color,
                ha="center", va="bottom", zorder=3,
                bbox=dict(fc=SURFACE, ec="none", pad=0.6))


ax.text(2, 87, "How the network corrects PyIRI's foF2 at a station", fontsize=15,
        color=INK, va="top")
ax.text(2, 82.5, "One hour, one station. The same steps give hmF2, with its own 81\n"
        "adjustments and a scale of 33.6 km. Top row: what the network sees.\n"
        "Middle row: where the station is. Bottom row: PyIRI and the result.",
        fontsize=10, color=INK_2, va="top", linespacing=1.4)

H = 17
# top row: drivers to coefficient adjustments
b1 = box(2, 56, 30, H + 2, "1", "Space-weather drivers",
         "F10.7: today, yesterday, 81-day mean (3)\n"
         "Kp: last 8 three-hour blocks (8)\n"
         "Dst: each of the last 24 hours (24)\n"
         "AE (log): each of the last 24 hours (24)\n"
         "Day of year, as sine and cosine (2)\n"
         "= 61 numbers, no latitude or longitude", "data")
b2 = box(38, 59, 20, H - 1, "2", "Standardize",
         "Each index: subtract its\nmean, divide by its SD\n(from the training hours)\n\n"
         "61 numbers, mean 0, SD 1", "fixed")
b3 = box(64, 56, 30, H + 2, "3", "Neural network (MLP)",
         "61 inputs\n  -> 64 units, GELU\n  -> 64 units, GELU\n  -> 162 outputs\n"
         "18,658 weights, the only trained part", "trained")
b4 = box(100, 59, 26, H - 1, "4", "Coefficient adjustments",
         "162 outputs split into 81 for foF2\nand 81 for hmF2, then scaled to\n"
         "real units (foF2 x 1.16 MHz)\n\n81 numbers: dC1 ... dC81", "trained")

# middle row: station location to basis patterns
b5 = box(2, 31, 30, H, "5", "Station and time",
         "Station latitude and longitude\nUT hour and month\n\n"
         "Location enters here, never\ninto the network", "data")
b6 = box(38, 31, 20, H, "6", "Magnetic position",
         "PyIRI's Apex transform:\nquasi-dipole latitude and\nmagnetic local time\n"
         "of the station this hour", "pyiri")
b7 = box(64, 31, 30, H, "7", "81 global patterns (basis)",
         "PyIRI's own spherical harmonics,\nread off at the station: the first\n"
         "81 of the 900 PyIRI uses\n81 numbers: F1 ... F81\n"
         "Finest feature about 2,200 km", "pyiri")
b8 = box(100, 31, 26, H, "8", "Correction at the station",
         "Weight each pattern by its\nadjustment and add them up:\n"
         "dC1 x F1 + ... + dC81 x F81\n\n"
         "The sum PyIRI does itself, but\nwith the network's weights", "fixed")

# bottom row: PyIRI and the final output
b9 = box(64, 6, 30, H - 2, "9", "PyIRI as shipped",
         "Same station and hour, F10.7.\nPyIRI's own coefficients: its full\n"
         "set of 900 patterns (degree 29)\n\nfoF2 from PyIRI (MHz)", "pyiri")
b10 = box(100, 6, 26, H - 2, "10", "Final foF2",
          "PyIRI's foF2\n+ correction from step 8\n\n= corrected foF2 (MHz)", "data")
b11 = box(131, 6, 17, H - 2, "", "Training only",
          "Compare with the\nionosonde's foF2.\nThe error updates\nthe weights in step 3.",
          "data")

# main flow
arrow((32.8, 67), (37.2, 67), label="61")
arrow((58.8, 67), (63.2, 67), label="61")
arrow((94.8, 67), (99.2, 67), label="162")
arrow((14, 30.6), (14, 22), color=MUTED)
arrow((32.8, 40), (37.2, 40))
arrow((58.8, 40), (63.2, 40), label="2")
arrow((94.8, 40), (99.2, 40), label="81")
arrow((113, 58.6), (113, 48.4), label="81 adjustments", lpos=0.5, loff=(9, -1))
arrow((113, 30.6), (113, 21.4), label="+ correction", loff=(7.5, -1))
arrow((94.8, 13.5), (99.2, 13.5), label="foF2")
arrow((126.8, 13.5), (130.6, 13.5), color=TRAIN_LOOP, ls="--")
ax.text(15.5, 27.5, "location and time also\nfeed PyIRI (9)", fontsize=8.5,
        color=MUTED, ha="left", va="top")
arrow((14, 22), (63.2, 13.5), color=MUTED, rad=0.15)

# training feedback: from the training box up and over to the network
xs, top = 139.5, 78.5
ax.plot([xs, xs], [21.4, top], color=TRAIN_LOOP, lw=1.6, ls="--", zorder=1)
ax.plot([xs, 79], [top, top], color=TRAIN_LOOP, lw=1.6, ls="--", zorder=1)
arrow((79, top), (79, 76.2), color=TRAIN_LOOP, ls="--")
ax.text(138.5, top + 0.8, "training only: the error adjusts the network's weights; "
        "nothing else changes", fontsize=8.5, color=TRAIN_LOOP, ha="right",
        va="bottom")

# legend
for i, (fc, ec, lab) in enumerate(((TRAINED, TRAINED_EDGE, "learned in training"),
                                   (PYIRI, PYIRI_EDGE, "PyIRI 0.1.7's own code, unchanged"),
                                   (FIXED, FIXED_EDGE, "fixed, written for this project"),
                                   (DATA, DATA_EDGE, "input or output"))):
    x0 = 2 + i * 31
    ax.add_patch(FancyBboxPatch((x0, 1.2), 3, 2.2, boxstyle="round,pad=0.2",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x0 + 4.2, 2.3, lab, fontsize=9, color=INK_2, va="center")

out = sys.argv[1] if len(sys.argv) > 1 else "notes/pipeline.png"
fig.savefig(out, dpi=150, facecolor=SURFACE)
print("wrote", out)
