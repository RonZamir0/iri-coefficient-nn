"""E003: which usable stations did IRTAM never assimilate in 2015?

Reads the GAMBIT foF2 and hmF2 responses saved by iricoeff.fetch_irtam,
takes the union of the assimilated-station lists, and applies the rule fixed in
brain/experiments/E003_irtam_free.md.

    PYTHONPATH=src python3 scripts/e003_irtam_free.py --irtam data/irtam_2015 \
        --stations data/stations.json --out data/e003
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

MIN_FREE = 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--irtam", default="data/irtam_2015")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--out", default="data/e003")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    inv = json.load(open(args.stations))
    usable = sorted(s["ursi"] for s in inv
                    if s.get("lat") is not None and s.get("cycle", 0) >= 9)

    files = sorted(glob.glob(os.path.join(args.irtam, "*.npz")),
                   key=lambda f: os.path.basename(f).split("_", 1)[1])
    per_char = {}
    union, growth = set(), []
    for f in files:
        char = os.path.basename(f).split("_", 1)[0]
        st = set(np.load(f)["stations"].tolist())
        per_char.setdefault(char, []).append(len(st))
        union |= st
        growth.append(len(union & set(usable)))
    n = len(files)
    print(f"samples: {n} files; " + "; ".join(
        f"{c} {len(v)} files, stations per list min {min(v)} median "
        f"{int(np.median(v))} max {max(v)}" for c, v in sorted(per_char.items())))
    print(f"assimilated anywhere: {len(union)} codes, {len(union & set(usable))} "
          f"of {len(usable)} usable")
    marks = [growth[max(0, int(round(n * k / 10)) - 1)] for k in range(1, 11)]
    print("usable assimilated after each tenth of samples: "
          + " ".join(str(m) for m in marks))
    late = growth[-1] - growth[int(n * 0.75) - 1]
    print(f"growth in the last quarter: {late}"
          + (" -> IRTAM-free set is an upper bound" if late else ""))

    free = [u for u in usable if u not in union]
    verdict = "headline split stands" if len(free) >= MIN_FREE else "D8 fallback"
    print(f"IRTAM-free usable stations: {len(free)}: {' '.join(free)}")
    print(f"DECISION: {len(free)} vs {MIN_FREE} -> {verdict}")
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"files": n, "usable": usable, "assimilated": sorted(union),
                   "irtam_free": free, "late_growth": late, "verdict": verdict},
                  fh, indent=1)
    print(f"wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
