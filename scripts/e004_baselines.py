"""E004, the baseline ladder: PyIRI plus a fitted offset, on the frozen splits.

Rungs 0 to 3 of objective.md: no offset, one global offset, one per station,
one per station and local-time hour. No drivers and no network. Each is fitted
on a split's training hours or stations and scored per station on its test
set. The protocol is fixed in brain/experiments/E004_baselines.md.

    PYTHONPATH=src python3 scripts/e004_baselines.py --labels data/labels \
        --stations data/stations.json --drivers data/drivers.parquet \
        --splits splits/v1.json --out data/e004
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
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

YEARS = range(2010, 2021)
RUNGS = (0, 1, 2, 3)
MIN_SCORED = {"year": 100, "storm": 50, "station": 100}
MIN_STATION_FIT, MIN_BIN_FIT = 100, 20
N_BOOT = 1000
FLAG_SHARE = 0.8
E002 = {"foF2": (271942, 1.344), "hmF2": (192290, 32.299)}


def load_all(labels: str, codes: list[str], lat, lon, drivers: str):
    """Hourly observations and PyIRI as shipped, (param, hour, station), 2010 to 2020."""
    hours = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31 23:00", freq="h")
    obs = np.full((len(g.PARAMS), hours.size, len(codes)), np.nan)
    pyiri = np.full_like(obs, np.nan)
    drv = pd.read_parquet(drivers).set_index("datetime").reindex(hours)
    removed = {p: 0 for p in g.PARAMS}
    no_f107, coord_err, have_2015 = 0, 0.0, []
    off = 0
    for year in YEARS:
        n = int(((hours >= f"{year}-01-01") & (hours < f"{year + 1}-01-01")).sum())
        cols = [i for i, c in enumerate(codes)
                if os.path.exists(os.path.join(labels, f"{c}_{year}.parquet"))]
        if cols:
            paths = [os.path.join(labels, f"{codes[i]}_{year}.parquet") for i in cols]
            o, _, la, lo, rem, _ = g.load_labels(paths, year)
            obs[:, off:off + n, cols] = o
            coord_err = max(coord_err, np.abs(la - lat[cols]).max(),
                            np.abs((lo - lon[cols] + 180) % 360 - 180).max())
            for p in g.PARAMS:
                removed[p] += rem[p]
        if year == 2015:
            have_2015 = cols
        f107 = drv.f107.values[off:off + n].reshape(-1, 24)[:, 0]
        no_f107 += int(np.isnan(f107).sum())
        pyiri[:, off:off + n], _, _ = g.pyiri_shipped(year, lat, lon, f107)
        off += n
    return hours, obs, pyiri, removed, no_f107, coord_err, have_2015


def fit_offsets(R: np.ndarray, fit: np.ndarray, lt: np.ndarray):
    """Rung 1 to 3 offsets from residuals R (hour, station) where ``fit`` holds."""
    m = fit & np.isfinite(R)
    Rz = np.where(m, R, 0.0)
    g1 = Rz.sum() / m.sum()
    n_s = m.sum(0)
    o2 = np.where(n_s >= MIN_STATION_FIT, Rz.sum(0) / np.maximum(n_s, 1), g1)
    o3 = np.tile(o2, (24, 1))
    for b in range(24):
        mb = m & (lt == b)
        nb = mb.sum(0)
        o3[b] = np.where(nb >= MIN_BIN_FIT, np.where(mb, R, 0.0).sum(0)
                         / np.maximum(nb, 1), o2)
    fell = {"rung2": int((n_s < MIN_STATION_FIT).sum()),
            "rung3": int(sum(((m & (lt == b)).sum(0) < MIN_BIN_FIT).sum()
                             for b in range(24)))}
    return g1, o2, o3, fell


def offset(rung: int, g1, o2, o3, lt):
    S = lt.shape[1]
    return {0: np.zeros(lt.shape), 1: np.full(lt.shape, g1),
            2: np.broadcast_to(o2, lt.shape), 3: o3[lt, np.arange(S)]}[rung]


def sse_n(err: np.ndarray, score: np.ndarray):
    m = score & np.isfinite(err)
    return np.where(m, err ** 2, 0.0).sum(0), m.sum(0), np.where(m, err, 0.0).sum(0)


def summarize(rmse: dict, n: np.ndarray, min_n: int, rungs):
    """Median and mean RMSE across scored stations, share of rung 0 MSE removed."""
    ok = n >= min_n
    out = {"scored": int(ok.sum())}
    for k in rungs:
        r = rmse[k][ok]
        share = 1.0 - (rmse[k][ok] / rmse[0][ok]) ** 2
        out[k] = {"median": float(np.median(r)), "mean": float(r.mean()),
                  "share": float(np.median(share)),
                  "beats0": int((rmse[k][ok] < rmse[0][ok]).sum())}
    return out


def print_summary(split: str, p: str, s: dict, rungs, unit: str, ci=None):
    print(f"{split} {p}: {s['scored']} stations scored")
    for k in rungs:
        x = s[k]
        extra = f", median 95% {ci[k][0]:.3f} to {ci[k][1]:.3f}" if ci else ""
        print(f"  rung {k}: median {x['median']:.3f} {unit}, mean {x['mean']:.3f}, "
              f"median share of rung-0 MSE removed {x['share']:+.3f}, "
              f"beats rung 0 at {x['beats0']} of {s['scored']}{extra}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--out", default="data/e004")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    inv = json.load(open(args.stations))
    usable = sorted((s for s in inv if s.get("lat") is not None
                     and s.get("cycle", 0) >= 9), key=lambda s: s["ursi"])
    codes = [s["ursi"] for s in usable]
    lat = np.array([s["lat"] for s in usable])
    lon = np.array([s["lon"] for s in usable])
    spec = sp.load(args.splits)

    hours, obs, pyiri, removed, no_f107, coord_err, have_2015 = load_all(
        args.labels, codes, lat, lon, args.drivers)
    R = obs - pyiri
    print(f"stations {len(codes)}, hours {hours.size}, days without F10.7 {no_f107}, "
          f"label vs inventory coordinates differ by at most {coord_err:.4f} deg")
    for i, p in enumerate(g.PARAMS):
        have = np.isfinite(R[i]).sum(0)
        print(f"{p}: {removed[p]} records removed by bounds {g.BOUNDS[p]}; "
              f"station-hours {int(have.sum())}, per station min {have.min()} "
              f"median {int(np.median(have))} max {have.max()}")

    # pipeline check against E002 before anything else
    y15 = hours.year == 2015
    ok = True
    for i, p in enumerate(g.PARAMS):
        r = R[i][y15][:, have_2015]
        r = r[np.isfinite(r)]
        rmse = float(np.sqrt((r ** 2).mean()))
        match = r.size == E002[p][0] and round(rmse, 3) == E002[p][1]
        ok &= match
        print(f"check 2015 rung 0 {p}: n {r.size}, rmse {rmse:.3f} against E002 "
              f"n {E002[p][0]}, rmse {E002[p][1]} -> {'match' if match else 'MISMATCH'}")
    if not ok:
        sys.exit("pipeline check failed; stop and find out why")

    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    units = {"foF2": "MHz", "hmF2": "km"}
    rows, summary = [], {}

    # year and storm splits: every station, train hours versus test hours
    for axis in ("year", "storm"):
        lab = sp.time_labels(spec, axis, hours).to_numpy()
        fit = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
        test = np.broadcast_to((lab == sp.TEST)[:, None], lt.shape)
        if axis == "storm":
            storm_of = np.full(hours.size, -1)
            tests = [s for s in spec["storms"] if s["split"] == sp.TEST]
            lo, hi = spec["storm_window_hours"]
            for j, s in enumerate(tests):
                t = pd.Timestamp(s["t_min"])
                storm_of[(hours >= t + pd.Timedelta(hours=lo))
                         & (hours <= t + pd.Timedelta(hours=hi)) & (lab == sp.TEST)] = j
        for i, p in enumerate(g.PARAMS):
            g1, o2, o3, fell = fit_offsets(R[i], fit, lt)
            rmse, per_storm = {}, {}
            for k in RUNGS:
                err = R[i] - offset(k, g1, o2, o3, lt)
                sse, n, bias = sse_n(err, test)
                rmse[k] = np.sqrt(sse / np.maximum(n, 1))
                for c in range(len(codes)):
                    rows.append({"split": axis, "fold": "", "station": codes[c],
                                 "param": p, "rung": k, "n": int(n[c]),
                                 "rmse": float(rmse[k][c]) if n[c] else np.nan,
                                 "bias": float(bias[c] / n[c]) if n[c] else np.nan,
                                 "nearest_train_km": np.nan})
                if axis == "storm":
                    per_storm[k] = np.stack([sse_n(err, test & (storm_of == j)[:, None])[:2]
                                             for j in range(len(tests))])
            s = summarize(rmse, n, MIN_SCORED[axis], RUNGS)
            s["fallbacks"] = fell
            ci = None
            if axis == "storm":
                rng = np.random.default_rng(0)
                ci, meds = {}, {k: [] for k in RUNGS}
                for _ in range(N_BOOT):
                    pick = rng.integers(0, len(tests), len(tests))
                    for k in RUNGS:
                        sse_b, n_b = per_storm[k][pick].sum(0)
                        good = n_b >= MIN_SCORED[axis]
                        if good.any():
                            meds[k].append(np.median(np.sqrt(sse_b[good] / n_b[good])))
                for k in RUNGS:
                    ci[k] = [float(np.percentile(meds[k], 2.5)),
                             float(np.percentile(meds[k], 97.5))]
                s["median_ci"] = ci
            summary[f"{axis} {p}"] = s
            print_summary(axis, p, s, RUNGS, units[p], ci)
            print(f"  fallbacks: {fell['rung2']} stations to rung 1, "
                  f"{fell['rung3']} station-hour bins to rung 2")

    # station split: rung 1 from the other folds, rungs 0 and 1 scored
    folds = spec["station"]["folds"]
    for i, p in enumerate(g.PARAMS):
        rmse = {0: np.full(len(codes), np.nan), 1: np.full(len(codes), np.nan)}
        n_all = np.zeros(len(codes), dtype=int)
        for f, fold in enumerate(folds):
            held = np.array([c in fold for c in codes])
            fit = np.broadcast_to(~held[None, :], lt.shape)
            g1, _, _, _ = fit_offsets(R[i], fit, lt)
            score = np.broadcast_to(held[None, :], lt.shape)
            near = [min(great_circle(lat[c], lon[c], lat[t], lon[t])
                        for t in np.flatnonzero(~held)) for c in np.flatnonzero(held)]
            for k in (0, 1):
                err = R[i] - (g1 if k else 0.0)
                sse, n, bias = sse_n(err, score)
                for c, d in zip(np.flatnonzero(held), near):
                    rmse[k][c] = np.sqrt(sse[c] / n[c]) if n[c] else np.nan
                    n_all[c] = n[c]
                    rows.append({"split": "station", "fold": f, "station": codes[c],
                                 "param": p, "rung": k, "n": int(n[c]),
                                 "rmse": float(rmse[k][c]),
                                 "bias": float(bias[c] / n[c]) if n[c] else np.nan,
                                 "nearest_train_km": d})
        s = summarize(rmse, n_all, MIN_SCORED["station"], (0, 1))
        summary[f"station {p}"] = s
        print_summary("station", p, s, (0, 1), units[p])

    # pre-registered hypothesis and flag
    y = summary["year foF2"]
    held = y[2]["beats0"] > y["scored"] / 2
    print(f"HYPOTHESIS: year test foF2, rung 2 beats rung 0 at {y[2]['beats0']} of "
          f"{y['scored']} -> {'holds' if held else 'refuted'}")
    flag = y[3]["share"] > FLAG_SHARE
    print(f"FLAG: rung 3 removes {y[3]['share']:.3f} of rung-0 foF2 MSE at the median "
          f"station on the year test vs {FLAG_SHARE} -> {'RAISED' if flag else 'not raised'}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "hypothesis_holds": bool(held),
                   "flag_raised": bool(flag)}, fh, indent=1, default=str)
    print(f"wrote {args.out}/per_station.csv and summary.json")


if __name__ == "__main__":
    main()
