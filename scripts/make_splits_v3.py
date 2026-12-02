"""Freeze splits/v3.json, v4.json or v5.json: the final dataset's splits.

v3 (D17): years 2000 to 2024, validation 2001 and 2017. v4 (D18): years 2010
to 2024, validation 2014 and 2017, since NOAA's daily files barely exist
before 2010. Both: test 2023 and 2024, training the rest, with D10's 72 h gap.
v5 (D21): years 2010 to 2026, test 2025 and 2026, validation 2014 and 2017,
and v4's 103 stations and folds unchanged, so the release model trains on
the same stations as E016's; only hours are counted for them.
Label files outside the years are ignored. The storms are D14's Kp G1 events over the
whole range, found as splits/g1_v1.json found them; each takes the label of
the year of its peak, so the year axis never cuts a storm, and they are
listed train, then val, then test so a held-out window is never overwritten.

Stations come from data/labels_full and are admitted if they have at least
MIN_TRAIN_HOURS hours with a valid foF2 label in the training hours, counted
with E001's hourly loader. v2's five folds are kept for its 59 stations.
Each new admitted station, in alphabetical order, joins the fold of any
station within 20 km (D10), else the fold whose nearest member is farthest
from it (ties to the lower fold), as D16. Coordinates come from
data/positions_full.json and are written into the JSON. Only label counts
and positions are read, never model results. Run once; the JSON is
committed.

    PYTHONPATH=src python3 scripts/make_splits_v3.py --out splits/v3.json
    PYTHONPATH=src python3 scripts/make_splits_v3.py --v4 --out splits/v4.json
    PYTHONPATH=src python3 scripts/make_splits_v3.py --version 5 --drivers data/drivers_v5.parquet --out splits/v5.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e008_activity_classes as e8                       # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

VERSIONS = {3: ((2000, 2024), {"val": [2001, 2017], "test": [2023, 2024]}, "D17"),
            4: ((2010, 2024), {"val": [2014, 2017], "test": [2023, 2024]}, "D18"),
            5: ((2010, 2026), {"val": [2014, 2017], "test": [2025, 2026]}, "D21")}
GAP_HOURS = 72
STORM_WINDOW = (-24, 72)
MIN_TRAIN_HOURS = 500
COLOCATED_KM = 20.0
ORDER = {sp.TRAIN: 0, sp.VAL: 1, sp.TEST: 2}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2", default="splits/v2.json")
    ap.add_argument("--positions", default="data/positions_full.json")
    ap.add_argument("--drivers", default="data/drivers_full.parquet")
    ap.add_argument("--labels", default="data/labels_full")
    ap.add_argument("--out", default="splits/v3.json")
    ap.add_argument("--v4", action="store_true")
    ap.add_argument("--version", type=int, choices=(3, 4, 5))
    ap.add_argument("--v4-file", default="splits/v4.json")
    args = ap.parse_args()
    version = args.version or (4 if args.v4 else 3)
    keep = None
    if version == 5:
        v4 = sp.load(args.v4_file)
        keep = {c for c, s in v4["station"]["stations"].items() if s["admitted"]}
    YEARS, YEAR_SPLIT, decision = VERSIONS[version]

    hours = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-31 23:00", freq="h")
    kp = pd.read_parquet(args.drivers).set_index("datetime").kp.reindex(hours)
    storms = []
    for t in e8.kp_events(kp, e8.G1_KP):
        y = t.year
        label = sp.TEST if y in YEAR_SPLIT["test"] else sp.VAL if y in YEAR_SPLIT["val"] \
            else sp.TRAIN
        storms.append({"t_min": t.isoformat(), "kp_max": float(kp.loc[t]), "split": label})
    spec = {"version": version, "created": dt.date.today().isoformat(),
            "decision": f"{decision} in brain/decisions.md",
            "event": "Kp >= 5 runs, peak the first hour of the highest block, "
                     "peaks within 72 h merged (D14)",
            "years": list(YEARS), "gap_hours": GAP_HOURS,
            "storm_window_hours": list(STORM_WINDOW), "year": YEAR_SPLIT,
            "storms": sorted(storms, key=lambda s: (ORDER[s["split"]], s["t_min"]))}
    lab = sp.time_labels(spec, "year", hours)
    train = (lab == sp.TRAIN).to_numpy()
    print(f"G1 events: {len(storms)}; " + ", ".join(
        f"{k} {sum(s['split'] == k for s in storms)}" for k in ORDER))
    print("year split hours: " + ", ".join(
        f"{k} {int((lab == k).sum())}" for k in (sp.TRAIN, sp.VAL, sp.TEST, sp.GAP)))

    pos_all = json.load(open(args.positions))
    files: dict[str, list[int]] = {}
    for f in sorted(os.listdir(args.labels)):
        if f.endswith(".parquet"):
            c, y = f[:-8].rsplit("_", 1)
            if YEARS[0] <= int(y) <= YEARS[1] and (keep is None or c in keep):
                files.setdefault(c, []).append(int(y))
    stations = {}
    for c, ys in sorted(files.items()):
        n = {sp.TRAIN: 0, sp.VAL: 0, sp.TEST: 0}
        for y in ys:
            ok = np.isfinite(g.load_labels([os.path.join(args.labels, f"{c}_{y}.parquet")],
                                           y)[0][0, :, 0])
            sel = lab[hours.year == y].to_numpy()
            for k in n:
                n[k] += int((ok & (sel == k)).sum())
        p = pos_all[c]
        stations[c] = {"lat": p["lat"], "lon": p["lon"], "coords": p["coords"],
                       "years": ys, "foF2_hours": n,
                       "admitted": n[sp.TRAIN] >= MIN_TRAIN_HOURS or keep is not None}

    v2 = sp.load(args.v2) if keep is None else v4
    folds = [[c for c in f] for f in v2["station"]["folds"]]
    dropped = [c for f in folds for c in f if not stations[c]["admitted"]]
    assert not dropped, f"v2 stations below {MIN_TRAIN_HOURS} training hours: {dropped}"
    pos = {c: (stations[c]["lat"], stations[c]["lon"]) for f in folds for c in f}
    for c in sorted(c for c, s in stations.items() if s["admitted"] and c not in pos):
        la, lo = stations[c]["lat"], stations[c]["lon"]
        twin = [k for k, (a, b) in pos.items() if great_circle(la, lo, a, b) < COLOCATED_KM]
        if twin:
            f = next(i for i, fold in enumerate(folds) if twin[0] in fold)
            why = f"co-located with {twin[0]}"
        else:
            near = [min(great_circle(la, lo, *pos[k]) for k in fold) for fold in folds]
            f = int(np.argmax(near))
            why = f"nearest member {near[f]:.0f} km, the farthest of the folds"
        folds[f].append(c)
        pos[c] = (la, lo)
        print(f"{c} {la:.1f}, {lo:.1f}: train {stations[c]['foF2_hours'][sp.TRAIN]} h "
              f"-> fold {f + 1} ({why})")
    folds = [sorted(f) for f in folds]
    for i, f in enumerate(folds):
        for c in f:
            stations[c]["fold"] = i + 1
    out = [c for c, s in stations.items() if not s["admitted"]]
    print(f"left out ({len(out)}, under {MIN_TRAIN_HOURS} training hours): " + ", ".join(
        f"{c} {stations[c]['foF2_hours'][sp.TRAIN]}" for c in out))

    spec["station"] = {"basis": "leave-station-out over the folds (D8 fallback, D15)",
                       "min_train_hours_foF2": MIN_TRAIN_HOURS,
                       "folds": folds, "stations": stations}
    with open(args.out, "w") as fh:
        json.dump(spec, fh, indent=1)
    tot = {k: sum(s["foF2_hours"][k] for s in stations.values() if s["admitted"])
           for k in ORDER}
    print(f"admitted {sum(len(f) for f in folds)} stations; folds "
          + ", ".join(str(len(f)) for f in folds)
          + "; foF2 hours " + ", ".join(f"{k} {v}" for k, v in tot.items())
          + f"; wrote {args.out}")


if __name__ == "__main__":
    main()
