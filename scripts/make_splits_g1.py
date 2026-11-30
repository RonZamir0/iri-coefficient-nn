"""Freeze the G1 storm split into splits/g1_v1.json (D13).

v1's storm split (D10) with Kp G1 events in place of Dst storms: runs of Kp of
5 or more, peaks within 72 h merged, as E008 defines them. Each event is dealt
train, val or test by v1's own rule, every third test and every sixth of the
rest val, in time order. Windows and gaps are v1's. Events are listed train,
then val, then test, so that iricoeff.splits.time_labels, which lets a later
window overwrite an earlier one, never cuts a held-out window with a training
one. Nothing here looks at labels or model results. Run once; the JSON is
committed and scripts read it through iricoeff.splits like v1.

    PYTHONPATH=src python3 scripts/make_splits_g1.py --out splits/g1_v1.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e008_activity_classes as e8                       # noqa: E402
import make_splits as ms                                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402

ORDER = {sp.TRAIN: 0, sp.VAL: 1, sp.TEST: 2}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--out", default="splits/g1_v1.json")
    args = ap.parse_args()

    hours = pd.date_range(f"{ms.YEARS[0]}-01-01", f"{ms.YEARS[1]}-12-31 23:00", freq="h")
    kp = pd.read_parquet(args.drivers).set_index("datetime").kp.reindex(hours)
    peaks = e8.kp_events(kp, e8.G1_KP)
    events = [{"t_min": t.isoformat(), "kp_max": float(kp.loc[t]),
               "split": ms.storm_split(i)} for i, t in enumerate(peaks)]
    spec = {
        "version": "g1-1",
        "created": dt.date.today().isoformat(),
        "decision": "D13 in brain/decisions.md",
        "event": "Kp >= 5 runs, peak the first hour of the highest block, "
                 "peaks within 72 h merged (E008)",
        "years": list(ms.YEARS),
        "gap_hours": ms.GAP_HOURS,
        "storm_window_hours": list(ms.STORM_WINDOW),
        "storms": sorted(events, key=lambda s: (ORDER[s["split"]], s["t_min"])),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(spec, f, indent=1)

    print(f"G1 events: {len(events)}; " + ", ".join(
        f"{k} {sum(s['split'] == k for s in events)}" for k in ORDER))
    lab = sp.time_labels(spec, "storm", hours)
    print("G1 split hours: " + ", ".join(
        f"{k} {int((lab == k).sum())}" for k in (sp.TRAIN, sp.VAL, sp.TEST, sp.GAP)))
    lost = 0
    for s in events:
        if s["split"] != sp.TRAIN:
            t = pd.Timestamp(s["t_min"])
            w = lab[t + pd.Timedelta(hours=ms.STORM_WINDOW[0]):
                    t + pd.Timedelta(hours=ms.STORM_WINDOW[1])]
            lost += int(w.isin([sp.TRAIN, sp.GAP]).sum())
    print(f"held-out window hours lost to train or gap: {lost}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
