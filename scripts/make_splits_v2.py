"""Freeze splits/v2.json: v1 plus high-latitude stations in the folds (D16).

v1's year split, storm split, headline stations and 5 folds are copied
unchanged. Candidate stations from data/labels_highlat join the folds if
they have at least MIN_TRAIN_HOURS hours with a valid foF2 label in the year
split's train hours, counted with E001's hourly loader. Each one that joins,
in alphabetical order, goes to the fold whose nearest member is farthest from
it (ties to the lower fold), so neighbours are held out apart. Stations
closer than 20 km to a v2 station would join its fold (D10's co-location
rule); none is expected. Coordinates come from the inventory, else from
data/sao_coords.json (scripts/place_from_sao.py), and are written into the
JSON so the split does not depend on either file. Only label counts are
read, never model results. Run once; the JSON is committed.

    PYTHONPATH=src python3 scripts/make_splits_v2.py --out splits/v2.json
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
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

CANDIDATES = ("EI764", "KI167", "KS759", "LO168", "MM168", "NO369", "SMJ67",
              "SO166", "THJ77", "YA462")
MIN_TRAIN_HOURS = 500
COLOCATED_KM = 20.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1", default="splits/v1.json")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--sao", default="data/sao_coords.json")
    ap.add_argument("--labels", default="data/labels_highlat")
    ap.add_argument("--out", default="splits/v2.json")
    args = ap.parse_args()

    v1 = sp.load(args.v1)
    inv = {s["ursi"]: s for s in json.load(open(args.stations))}
    sao = json.load(open(args.sao))
    pos = {c: (inv[c]["lat"], inv[c]["lon"]) for f in v1["station"]["folds"] for c in f}

    hours = pd.date_range(f"{v1['years'][0]}-01-01", f"{v1['years'][1]}-12-31 23:00",
                          freq="h")
    train = (sp.time_labels(v1, "year", hours) == sp.TRAIN).to_numpy()
    added = {}
    for c in CANDIDATES:
        if inv[c].get("lat") is not None:
            lat, lon, src = inv[c]["lat"], inv[c]["lon"], "inventory"
        else:
            lat, lon, src = sao[c]["lat"], sao[c]["lon"], "SAO header"
        n_train, n_test = 0, 0
        for y in range(v1["years"][0], v1["years"][1] + 1):
            path = os.path.join(args.labels, f"{c}_{y}.parquet")
            if not os.path.exists(path):
                continue
            ok = np.isfinite(g.load_labels([path], y)[0][0, :, 0])
            sel = hours.year == y
            n_train += int((ok & train[sel]).sum())
            n_test += int(ok.sum()) if y in v1["year"]["test"] else 0
        keep = n_train >= MIN_TRAIN_HOURS
        added[c] = {"lat": lat, "lon": lon, "coords": src, "train_hours_foF2": n_train,
                    "test_hours_foF2": n_test, "joins": keep}
        print(f"{c}: {src} {lat:.2f}, {lon:.2f}; foF2 hours train {n_train}, test years "
              f"{n_test} -> {'joins' if keep else 'left out'}")

    folds = [list(f) for f in v1["station"]["folds"]]
    for c in sorted(k for k, a in added.items() if a["joins"]):
        la, lo = added[c]["lat"], added[c]["lon"]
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
        added[c]["fold"] = f + 1
        print(f"{c} -> fold {f + 1} ({why})")
    folds = [sorted(f) for f in folds]

    fold_of = {c: i for i, f in enumerate(folds) for c in f}
    for c in ("GA762", "TR170", "JB57N") + tuple(sorted(k for k in added if added[k]["joins"])):
        d, k = min((great_circle(*pos[c], *pos[t]), t) for t in pos if fold_of[t] != fold_of[c])
        print(f"nearest other-fold station to {c}: {k} at {d:.0f} km")

    spec = {**v1, "version": 2, "created": dt.date.today().isoformat(),
            "decision": "D16 in brain/decisions.md",
            "station": {**v1["station"], "folds": folds, "added": added}}
    with open(args.out, "w") as fh:
        json.dump(spec, fh, indent=1)
    print("station folds: " + ", ".join(str(len(f)) for f in folds) + f"; wrote {args.out}")


if __name__ == "__main__":
    main()
