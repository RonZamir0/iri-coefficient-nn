"""E015, the baseline ladder on the final dataset (D17, D18), scored on validation years.

E004's rungs 0 to 3 on splits/v4.json's 103 stations, 2010 to 2024, fitted
on train hours and scored per station on the validation years 2014 and 2017.
Test-year labels are blanked on load and never read. The protocol is fixed
in brain/experiments/E015_final_baselines.md.

    PYTHONPATH=src python3 scripts/e015_final_baselines.py --out data/e015
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e004_baselines as e4                              # noqa: E402
import e005_first_network as e5                          # noqa: E402
import final_data as fd                                  # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

RUNGS = (0, 1, 2, 3)
MIN_SCORED = 100
N_BOOT = 1000
UNITS = {"foF2": "MHz", "hmF2": "km"}


def loader_check(old_labels: str, old_drivers: str, inventory: str) -> bool:
    """The final loader on data/labels, 2015, E002's 46 stations, against E002."""
    inv = json.load(open(inventory))
    usable = sorted((s for s in inv if s.get("lat") is not None
                     and s.get("cycle", 0) >= 9), key=lambda s: s["ursi"])
    usable = [s for s in usable
              if os.path.exists(os.path.join(old_labels, f"{s['ursi']}_2015.parquet"))]
    codes = [s["ursi"] for s in usable]
    _, obs, pyiri, _ = e5.load_all_with_basis(
        old_labels, codes, np.array([s["lat"] for s in usable]),
        np.array([s["lon"] for s in usable]), old_drivers, years=range(2015, 2016))
    ok = True
    for i, p in enumerate(g.PARAMS):
        r = obs[i] - pyiri[i]
        r = r[np.isfinite(r)]
        rmse = float(np.sqrt((r ** 2).mean()))
        match = r.size == e4.E002[p][0] and round(rmse, 3) == e4.E002[p][1]
        ok &= match
        print(f"check loader, data/labels 2015 rung 0 {p} at {len(codes)} stations: "
              f"n {r.size}, rmse {rmse:.3f} against E002 n {e4.E002[p][0]}, rmse "
              f"{e4.E002[p][1]} -> {'match' if match else 'MISMATCH'}")
    return ok, codes


def score_block(R, lt, fit, score, rungs=RUNGS):
    """Per-station RMSE, n and bias of each rung fitted on fit, scored on score."""
    g1, o2, o3, fell = e4.fit_offsets(R, fit, lt)
    out = {}
    for k in rungs:
        sse, n, bias = e4.sse_n(R - e4.offset(k, g1, o2, o3, lt), score)
        out[k] = (np.sqrt(sse / np.maximum(n, 1)), n, bias / np.maximum(n, 1), sse)
    return out, fell


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-labels", default="data/labels")
    ap.add_argument("--old-drivers", default="data/drivers.parquet")
    ap.add_argument("--inventory", default="data/stations.json")
    ap.add_argument("--out", default="data/e015")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ok, e002_codes = loader_check(args.old_labels, args.old_drivers, args.inventory)
    if not ok:
        sys.exit("loader check failed; stop and find out why")

    hours, obs, pyiri, _, codes, lat, lon, spec = fd.load(lock_test=True)
    test_years = hours.year.isin(spec["year"][sp.TEST])
    assert not np.isfinite(obs[:, test_years]).any(), "a test-year label is readable"
    R = (obs - pyiri).astype(np.float64)
    del obs
    print(f"stations {len(codes)}, hours {hours.size}, days without PyIRI "
          f"{int((~np.isfinite(pyiri).all((0, 2))).sum()) // 24}; test-year labels "
          f"blanked: {int(test_years.sum())} hours")

    y15 = hours.year == 2015
    cols = [codes.index(c) for c in e002_codes]
    for i, p in enumerate(g.PARAMS):
        r = R[i][y15][:, cols]
        r = r[np.isfinite(r)]
        print(f"data version, data/labels_full 2015 rung 0 {p} at the same "
              f"{len(cols)} stations: n {r.size} ({r.size / e4.E002[p][0] - 1:+.1%} "
              f"against E002), rmse {np.sqrt((r ** 2).mean()):.3f}")

    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    fit = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    val = lab == sp.VAL
    events = [s for s in spec["storms"] if s["split"] == sp.VAL]
    lo, hi = spec["storm_window_hours"]
    event_of = np.full(hours.size, -1)
    for j, s in enumerate(events):
        t = pd.Timestamp(s["t_min"])
        event_of[(hours >= t + pd.Timedelta(hours=lo)) & (hours <= t + pd.Timedelta(hours=hi))
                 & val] = j
    readouts = {"validation": val, **{str(y): val & (hours.year == y)
                                      for y in spec["year"][sp.VAL]},
                "G1 events": event_of >= 0}

    rows, summary = [], {}
    for i, p in enumerate(g.PARAMS):
        for name, mask in readouts.items():
            score = np.broadcast_to(mask[:, None], lt.shape)
            res, fell = score_block(R[i], lt, fit, score)
            rmse = {k: v[0] for k, v in res.items()}
            n = res[0][1]
            s = e4.summarize(rmse, n, MIN_SCORED, RUNGS)
            s["fallbacks"] = fell
            ci = None
            if name == "G1 events":
                g1, o2, o3, _ = e4.fit_offsets(R[i], fit, lt)
                per = {}
                for k in RUNGS:
                    err = R[i] - e4.offset(k, g1, o2, o3, lt)
                    per[k] = np.stack([e4.sse_n(err, np.broadcast_to(
                        (event_of == j)[:, None], lt.shape))[:2] for j in range(len(events))])
                rng = np.random.default_rng(0)
                meds = {k: [] for k in RUNGS}
                for _ in range(N_BOOT):
                    pick = rng.integers(0, len(events), len(events))
                    for k in RUNGS:
                        sse_b, n_b = per[k][pick].sum(0)
                        good = n_b >= MIN_SCORED
                        if good.any():
                            meds[k].append(np.median(np.sqrt(sse_b[good] / n_b[good])))
                ci = {k: [float(np.percentile(meds[k], 2.5)),
                          float(np.percentile(meds[k], 97.5))] for k in RUNGS}
                s["median_ci"] = ci
            summary[f"{name} {p}"] = s
            e4.print_summary(name, p, s, RUNGS, UNITS[p], ci)
            for k in RUNGS:
                for c in range(len(codes)):
                    nc = int(res[k][1][c])
                    rows.append({"readout": name, "fold": "", "station": codes[c],
                                 "param": p, "rung": k, "n": nc,
                                 "rmse": float(res[k][0][c]) if nc else np.nan,
                                 "bias": float(res[k][2][c]) if nc else np.nan,
                                 "nearest_train_km": np.nan})

    folds = spec["station"]["folds"]
    score_all = np.broadcast_to(val[:, None], lt.shape)
    for i, p in enumerate(g.PARAMS):
        rmse = {0: np.full(len(codes), np.nan), 1: np.full(len(codes), np.nan)}
        n_all = np.zeros(len(codes), dtype=int)
        for f, fold in enumerate(folds):
            held = np.array([c in fold for c in codes])
            res, _ = score_block(R[i], lt, fit & ~held[None, :],
                                 score_all & held[None, :], rungs=(0, 1))
            for c in np.flatnonzero(held):
                d = min(great_circle(lat[c], lon[c], lat[t], lon[t])
                        for t in np.flatnonzero(~held))
                n_all[c] = res[0][1][c]
                for k in (0, 1):
                    rmse[k][c] = res[k][0][c]
                    rows.append({"readout": "station", "fold": f + 1, "station": codes[c],
                                 "param": p, "rung": k, "n": int(n_all[c]),
                                 "rmse": float(res[k][0][c]) if n_all[c] else np.nan,
                                 "bias": float(res[k][2][c]) if n_all[c] else np.nan,
                                 "nearest_train_km": d})
        s = e4.summarize(rmse, n_all, MIN_SCORED, (0, 1))
        summary[f"station {p}"] = s
        e4.print_summary("station, held-out fold", p, s, (0, 1), UNITS[p])

    v = summary["validation foF2"]
    held_h = v[2]["beats0"] > v["scored"] / 2
    print(f"HYPOTHESIS: validation foF2, rung 2 beats rung 0 at {v[2]['beats0']} of "
          f"{v['scored']} -> {'holds' if held_h else 'refuted'}")
    flag = v[3]["share"] > e4.FLAG_SHARE
    print(f"FLAG: rung 3 removes {v[3]['share']:.3f} of rung-0 foF2 MSE at the median "
          f"station on the validation years vs {e4.FLAG_SHARE} -> "
          f"{'RAISED' if flag else 'not raised'}")
    pins = {p: {k: round(summary[f"validation {p}"][k]["median"], 3) for k in (0, 2)}
            for p in g.PARAMS}
    print(f"PINS for the final model's check, validation medians: {pins}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "hypothesis_holds": bool(held_h),
                   "flag_raised": bool(flag), "pins": pins}, fh, indent=1, default=str)
    print(f"wrote {args.out}/per_station.csv and summary.json")


if __name__ == "__main__":
    main()
