"""E002, short-range decorrelation: E001 on every usable station, fitted with a floor.

E001's spread stations had no pair closer than 2,376 km, so the range the
gate's thresholds refer to was extrapolated. This reruns the decorrelation on
every usable station with 2015 data and fits r = c + a exp(-d / L). The
protocol is fixed in brain/experiments/E002_short_range.md.

    PYTHONPATH=src python3 scripts/e002_short_range.py --year 2015 \
        --labels data/labels --stations data/stations.json --out data/e002
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

COLOCATED_KM = 20.0
MIN_SHORT_PAIRS = 20                                     # under 1,000 km
LOW_LAT = 30.0
EDGES = [20, 250, 500, 1000, 2000, 3000, 5000, 10000, 20100]


def fit_floor(d: np.ndarray, r: np.ndarray):
    """Least-squares fit of r = c + a exp(-d / L). Returns (c, a, L)."""
    (c, a, L), _ = curve_fit(lambda d, c, a, L: c + a * np.exp(-d / L), d, r,
                             p0=(0.15, 0.5, 1500.0),
                             bounds=([-0.5, 0.0, 10.0], [1.0, 1.0, 2e4]))
    return float(c), float(a), float(L)


def decorrelation(R, dist, pairs, select, min_hours, boot=0, seed=0):
    """Pair correlations over the selected pairs, the floor fit, and its interval."""
    S = g.pair_stats(R, pairs)
    r, n = g.corr_from_stats(S.sum(1))
    use = select & (n >= min_hours) & np.isfinite(r)
    out = {"pairs": int(use.sum()), "short": int((use & (dist < 1000)).sum()),
           "r": r, "n": n, "use": use}
    if use.sum() < 6:
        return out
    try:
        out["c"], out["a"], out["L"] = fit_floor(dist[use], r[use])
    except RuntimeError:
        return out
    if boot:
        rng = np.random.default_rng(seed)
        Ls = []
        for _ in range(boot):
            pick = rng.integers(0, S.shape[1], S.shape[1])
            rb, nb = g.corr_from_stats(S[:, pick].sum(1))
            ub = select & (nb >= min_hours) & np.isfinite(rb)
            try:
                Ls.append(fit_floor(dist[ub], rb[ub])[2])
            except RuntimeError:
                continue
        out["L_ci"] = [float(np.percentile(Ls, 2.5)), float(np.percentile(Ls, 97.5))]
    return out


def band(L: float) -> str:
    return "proceed" if L >= g.CUTS[1] else "marginal" if L >= g.CUTS[0] else "refuted"


def report(name, res, dist):
    line = f"{name}: {res['pairs']} pairs, {res['short']} under 1,000 km"
    if "L" in res:
        line += (f"; c {res['c']:+.2f}, a {res['a']:.2f}, c+a {res['c'] + res['a']:.2f}, "
                 f"L {res['L']:,.0f} km")
    if "L_ci" in res:
        line += f" (95% {res['L_ci'][0]:,.0f} to {res['L_ci'][1]:,.0f})"
    print(line)
    cells = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        b = res["use"] & (dist >= lo) & (dist < hi)
        if b.any():
            cells.append(f"{lo}-{hi}: {np.mean(res['r'][b]):+.2f} (n {b.sum()})")
    print("    mean r by km  " + "; ".join(cells))
    return {k: v for k, v in res.items() if k in ("pairs", "short", "c", "a", "L", "L_ci")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, default=2015)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--out", default="data/e002")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    year = args.year

    inv = json.load(open(args.stations))
    usable = {s["ursi"] for s in inv if s.get("lat") is not None and s.get("cycle", 0) >= 9}
    paths = [p for p in sorted(glob.glob(os.path.join(args.labels, f"*_{year}.parquet")))
             if os.path.basename(p)[:-len(f"_{year}.parquet")] in usable]
    obs, codes, lat, lon, removed, kept = g.load_labels(paths, year)
    n_hours = obs.shape[1]
    print(f"stations {len(codes)}: {' '.join(codes)}")
    for i, p in enumerate(g.PARAMS):
        print(f"{p}: {kept[p]} records kept, {removed[p]} removed by bounds {g.BOUNDS[p]}")

    drv = pd.read_parquet(args.drivers).set_index("datetime").reindex(
        pd.date_range(f"{year}-01-01", periods=n_hours, freq="h"))
    f107_daily = drv.f107.values.reshape(-1, 24)[:, 0]
    pyiri, _, month_of_day = g.pyiri_shipped(year, lat, lon, f107_daily)
    resid = obs - pyiri
    months = np.repeat([m for _, m in month_of_day], 24)
    for i, p in enumerate(g.PARAMS):
        r = resid[i][np.isfinite(resid[i])]
        print(f"{p} residual: n {r.size}, mean {r.mean():+.3f}, std {r.std():.3f}, "
              f"rmse {np.sqrt((r ** 2).mean()):.3f}")

    pairs = list(itertools.combinations(range(len(codes)), 2))
    dist = np.array([great_circle(lat[i], lon[i], lat[j], lon[j]) for i, j in pairs])
    apart = dist > COLOCATED_KM
    low = np.array([abs(lat[i]) < LOW_LAT and abs(lat[j]) < LOW_LAT for i, j in pairs])
    high = np.array([abs(lat[i]) >= LOW_LAT and abs(lat[j]) >= LOW_LAT for i, j in pairs])
    storm = drv.kp.values >= g.STORM_KP

    S = g.pair_stats(resid[0], pairs)
    r_all, n_all = g.corr_from_stats(S.sum(1))
    for k in np.flatnonzero(~apart):
        i, j = pairs[k]
        print(f"co-located {codes[i]}-{codes[j]} {dist[k]:.0f} km: r {r_all[k]:+.2f} "
              f"over {int(n_all[k])} hours")

    full = decorrelation(resid[0], dist, pairs, apart, g.MIN_PAIR_HOURS, boot=g.N_BOOT)
    summary = {"stations": codes, "removed": removed,
               "decorrelation": {"foF2 residual": report("foF2 residual", full, dist)}}
    runs = {
        "foF2 anomaly": (g.anomaly(resid[0], months), apart, g.MIN_PAIR_HOURS),
        "hmF2 residual": (resid[1], apart, g.MIN_PAIR_HOURS),
        "foF2 quiet": (np.where(storm[:, None], np.nan, resid[0]), apart, g.MIN_PAIR_HOURS),
        "foF2 storm": (np.where(storm[:, None], resid[0], np.nan), apart, g.MIN_STORM_HOURS),
        "foF2 both under 30 deg": (resid[0], apart & low, g.MIN_PAIR_HOURS),
        "foF2 both 30 deg or more": (resid[0], apart & high, g.MIN_PAIR_HOURS),
    }
    for name, (R, select, min_h) in runs.items():
        summary["decorrelation"][name] = report(
            name, decorrelation(R, dist, pairs, select, min_h), dist)

    pd.DataFrame({"a": [codes[i] for i, _ in pairs], "b": [codes[j] for _, j in pairs],
                  "km": dist, "r_resid": full["r"], "hours": full["n"]}
                 ).to_csv(os.path.join(args.out, "pairs_foF2.csv"), index=False)

    if full["short"] < MIN_SHORT_PAIRS or "L" not in full:
        verdict = "inconclusive"
    else:
        verdict = band(full["L"])
    L = full.get("L", float("nan"))
    print(f"GATE: foF2 L = {L:,.0f} km, {full['short']} fitted pairs under 1,000 km "
          f"-> {verdict}")
    if "L_ci" in full:
        print(f"      interval bands: {band(full['L_ci'][0])} to {band(full['L_ci'][1])}")
    summary["verdict"] = verdict
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"wrote {args.out}/summary.json and pairs_foF2.csv")


if __name__ == "__main__":
    main()
