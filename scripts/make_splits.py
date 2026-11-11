"""Freeze the station, year and storm splits into splits/v1.json (D10).

Inputs are the drivers (for the storm list), the station inventory, and E003's
IRTAM-free stations. Nothing here looks at labels or model results. Run once;
the JSON is committed and every later script reads it through iricoeff.splits.

    PYTHONPATH=src python3 scripts/make_splits.py --out splits/v1.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os

import pandas as pd

from iricoeff import splits as sp
from iricoeff.stations import spread

YEARS = (2010, 2020)
YEAR_SPLIT = {"val": [2017], "test": [2014, 2019]}
GAP_HOURS = 72
STORM_WINDOW = (-24, 72)
N_VAL_STATIONS = 5
N_FOLDS = 5
COLOCATED_KM = 20.0      # E002's cut for co-located instruments


def storm_split(i: int) -> str:
    """Every third storm is test, every sixth of the rest val, in time order."""
    return sp.TEST if i % 3 == 2 else sp.VAL if i % 6 == 0 else sp.TRAIN


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--e003", default="data/e003/summary.json")
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--out", default="splits/v1.json")
    args = ap.parse_args()

    dst = pd.read_parquet(args.drivers).set_index("datetime").dst.loc[
        f"{YEARS[0]}":f"{YEARS[1]}"]
    storms = sp.find_storms(dst)
    for i, s in enumerate(storms):
        s["split"] = storm_split(i)

    inv = json.load(open(args.stations))
    usable = [s for s in inv if s.get("lat") is not None and s.get("cycle", 0) >= 9]
    e003 = json.load(open(args.e003))
    free = e003["irtam_free"] if e003["verdict"] == "headline split stands" else []

    # whole sites only: each site is represented by its best-covered station,
    # spread picks among those, and the pick brings its co-located twins along
    groups = sp.sites(usable, COLOCATED_KM)
    rep = {id(g): max(g, key=lambda s: s["cycle"]) for g in groups}
    members = {rep[id(g)]["ursi"]: [s["ursi"] for s in g] for g in groups}

    def spread_sites(gs, n):
        return [members[r["ursi"]] for r in spread([rep[id(g)] for g in gs], n)]

    rest = [g for g in groups if not any(s["ursi"] in free for s in g)]
    val = [c for site in spread_sites(rest, N_VAL_STATIONS) for c in site]
    train = sorted(s["ursi"] for g in rest for s in g if s["ursi"] not in val)
    order = spread_sites(groups, len(groups))
    folds = [sorted(c for site in order[k::N_FOLDS] for c in site)
             for k in range(N_FOLDS)]

    spec = {
        "version": 1,
        "created": dt.date.today().isoformat(),
        "decision": "D10 in brain/decisions.md",
        "years": list(YEARS),
        "gap_hours": GAP_HOURS,
        "storm_window_hours": list(STORM_WINDOW),
        "year": YEAR_SPLIT,
        "storms": storms,
        "station": {
            "headline": {"train": train, "val": sorted(val), "test": sorted(free)},
            "headline_basis": e003["verdict"],
            "folds": folds,
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(spec, f, indent=1)

    print(f"storms: {len(storms)} with Dst <= -100 nT; "
          + ", ".join(f"{k} {sum(s['split'] == k for s in storms)}"
                      for k in (sp.TRAIN, sp.VAL, sp.TEST)))
    hours = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-31 23:00", freq="h")
    for axis in ("year", "storm"):
        lab = sp.time_labels(spec, axis, hours).value_counts()
        print(f"{axis} split hours: " + ", ".join(
            f"{k} {int(lab.get(k, 0))}" for k in (sp.TRAIN, sp.VAL, sp.TEST, sp.GAP)))
    h = spec["station"]["headline"]
    print(f"station headline ({e003['verdict']}): train {len(h['train'])}, "
          f"val {len(h['val'])}, test {len(h['test'])}")
    print("station folds: " + ", ".join(str(len(f)) for f in folds))

    # station-years on disk per headline split, as a coverage check
    have = {}
    for p in glob.glob(os.path.join(args.labels, "*.parquet")):
        code, year = os.path.basename(p)[:-8].rsplit("_", 1)
        have.setdefault(code, set()).add(int(year))
    for k in (sp.TRAIN, sp.VAL, sp.TEST):
        n = sum(len(have.get(c, ())) for c in h[k])
        print(f"  {k} stations: {n} station-years on disk")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
