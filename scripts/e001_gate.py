"""E001, the gate: can a low-order coefficient correction represent PyIRI's error?

No network. On the spread stations over one year, measure

1. how fast PyIRI's error decorrelates with distance between stations,
2. how much of it a per-station constant, or a spherical-harmonic fit to the
   other stations at the same hour, removes, and
3. whether the per-hour least-squares coefficients depend on the drivers.

The protocol, thresholds and fallbacks are fixed in
brain/experiments/E001_gate.md; this script implements that and nothing else.

    PYTHONPATH=src python3 scripts/e001_gate.py --year 2015 \
        --labels data/labels --drivers data/drivers.parquet --out data/e001
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from iricoeff import basis
from iricoeff.stations import great_circle

warnings.filterwarnings("ignore", category=FutureWarning)

PARAMS = ("foF2", "hmF2")
BOUNDS = {"foF2": (1.0, 20.0), "hmF2": (150.0, 600.0)}
WINDOW = pd.Timedelta("7.5min")
MIN_PAIR_HOURS, MIN_STORM_HOURS = 500, 50
STORM_KP = 5.0
N_BOOT = 200
CUTS = (460.0, 1450.0)           # geometric midpoints of 300, 700, 3,000 km


def load_labels(paths: list[str], year: int):
    """Hourly median of records within WINDOW of each whole hour.

    Returns obs (param, hour of year, station), codes, lat, lon and the count of
    records the physical bounds removed.
    """
    n_hours = (dt.datetime(year + 1, 1, 1) - dt.datetime(year, 1, 1)).days * 24
    start = pd.Timestamp(year, 1, 1)
    obs = np.full((len(PARAMS), n_hours, len(paths)), np.nan)
    codes, lat, lon = [], [], []
    removed = {p: 0 for p in PARAMS}
    kept = {p: 0 for p in PARAMS}
    for s, path in enumerate(paths):
        df = pd.read_parquet(path)
        codes.append(df.ursi.iloc[0])
        lat.append(float(df.lat.iloc[0]))
        lon.append(float(df.lon.iloc[0]))
        hour = df.datetime.dt.round("h")
        df = df[(df.datetime - hour).abs() <= WINDOW].assign(hour=hour)
        for i, p in enumerate(PARAMS):
            if p not in df:
                continue
            lo, hi = BOUNDS[p]
            ok = df[p].between(lo, hi)
            removed[p] += int((df[p].notna() & ~ok).sum())
            kept[p] += int(ok.sum())
            med = df[ok].groupby("hour")[p].median()
            idx = ((med.index - start) / pd.Timedelta("1h")).astype(int)
            good = (idx >= 0) & (idx < n_hours)
            obs[i, idx[good], s] = med.values[good]
    return obs, codes, np.array(lat), np.array(lon), removed, kept


def pyiri_shipped(year: int, lat, lon, f107_daily: np.ndarray):
    """PyIRI as shipped (D1) on the hourly grid, plus each day's own-month SH basis.

    Returns pyiri (param, hour of year, station) and fsh (day, n_sh, 24, station)
    at the full basis, sliced later per lmax.
    """
    ut = np.arange(24.0)
    ops = {}

    def op(ym):
        if ym not in ops:
            ops[ym] = basis.build(*ym, ut, lat, lon, params=PARAMS,
                                  lmax=basis.LMAX_FULL)
        return ops[ym]

    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    pyiri = np.empty((len(PARAMS), len(days) * 24, lat.size))
    month_of_day = []
    for d, day in enumerate(days):
        m1, m2, fr1, fr2 = basis.months_for_day(day.year, day.month, day.day)
        pyiri[:, d * 24:(d + 1) * 24] = basis.predict_day(op(m1), op(m2), fr1,
                                                          fr2, f107_daily[d])
        month_of_day.append((day.year, day.month))
    fsh = {ym: op(ym).F_SH for ym in set(month_of_day)}
    return pyiri, fsh, month_of_day


def pair_stats(R: np.ndarray, pairs) -> np.ndarray:
    """Per-day sufficient statistics for Pearson correlation of each pair.

    R is (hour of year, station). Returns (pair, day, 6): n, sx, sy, sxx, syy, sxy.
    """
    Rd = R.reshape(-1, 24, R.shape[1])
    out = np.zeros((len(pairs), Rd.shape[0], 6))
    for k, (i, j) in enumerate(pairs):
        x, y = Rd[:, :, i], Rd[:, :, j]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(m, x, 0.0), np.where(m, y, 0.0)
        out[k] = np.stack([m.sum(1), x.sum(1), y.sum(1), (x * x).sum(1),
                           (y * y).sum(1), (x * y).sum(1)], axis=1)
    return out


def corr_from_stats(S: np.ndarray):
    n, sx, sy, sxx, syy, sxy = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        r = cov / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
    return r, n


def fit_length(d: np.ndarray, r: np.ndarray):
    """Least-squares fit of r = a exp(-d / L). Returns (a, L)."""
    (a, L), _ = curve_fit(lambda d, a, L: a * np.exp(-d / L), d, r,
                          p0=(0.5, 1500.0), bounds=([0.0, 10.0], [1.0, 2e4]))
    return float(a), float(L)


def decorrelation(R, dist, pairs, min_hours, boot=0, seed=0):
    """Pair correlations, the fitted (a, L), and a bootstrap interval on L."""
    S = pair_stats(R, pairs)
    r, n = corr_from_stats(S.sum(1))
    use = (n >= min_hours) & np.isfinite(r)
    out = {"pairs": int(use.sum()), "r": r, "n": n, "use": use}
    if use.sum() < 5:
        return out
    out["a"], out["L"] = fit_length(dist[use], r[use])
    if boot:
        rng = np.random.default_rng(seed)
        Ls = []
        for _ in range(boot):
            pick = rng.integers(0, S.shape[1], S.shape[1])
            rb, nb = corr_from_stats(S[:, pick].sum(1))
            ub = (nb >= min_hours) & np.isfinite(rb)
            if ub.sum() >= 5:
                Ls.append(fit_length(dist[ub], rb[ub])[1])
        out["L_ci"] = [float(np.percentile(Ls, 2.5)), float(np.percentile(Ls, 97.5))]
    return out


def anomaly(R: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Residual minus each station's month by UT-hour mean (at least 5 values)."""
    out = np.full_like(R, np.nan)
    hod = np.arange(R.shape[0]) % 24
    for m in np.unique(months):
        for h in range(24):
            rows = (months == m) & (hod == h)
            block = R[rows]
            cnt = np.isfinite(block).sum(0)
            mean = np.where(cnt >= 5, np.nanmean(block, 0), np.nan)
            out[rows] = block - mean
    return out


def loo_skill(R, fsh_of_hour, lmax):
    """Share of squared residual removed by an SH fit to the other stations.

    At each hour, each present station is predicted from the others present
    then, when they number at least n_sh + 2.
    """
    k = basis.n_sh(lmax)
    sse0 = sse = 0.0
    points = 0
    for t in range(R.shape[0]):
        present = np.flatnonzero(np.isfinite(R[t]))
        if present.size < k + 3:
            continue
        F = fsh_of_hour(t)[:k]                       # (k, station)
        for s in present:
            others = present[present != s]
            c, *_ = np.linalg.lstsq(F[:, others].T, R[t, others], rcond=None)
            sse += (R[t, s] - F[:, s] @ c) ** 2
            sse0 += R[t, s] ** 2
            points += 1
    return (1.0 - sse / sse0 if points else float("nan")), points


def fit_coefficients(R, fsh_of_hour, lmax, min_stations):
    """Per-hour least-squares dC at lmax, where the fit has full rank."""
    k = basis.n_sh(lmax)
    hours, coefs = [], []
    for t in range(R.shape[0]):
        present = np.flatnonzero(np.isfinite(R[t]))
        if present.size < min_stations:
            continue
        G = fsh_of_hour(t)[:k, present].T
        if np.linalg.matrix_rank(G) < k:
            continue
        coefs.append(np.linalg.lstsq(G, R[t, present], rcond=None)[0])
        hours.append(t)
    return np.array(hours, dtype=int), np.array(coefs)


def cv_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Leave-one-group-out R2 of an OLS fit with intercept."""
    X = np.column_stack([np.ones(len(y)), X])
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        beta, *_ = np.linalg.lstsq(X[~test], y[~test], rcond=None)
        pred[test] = X[test] @ beta
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", type=int, default=2015)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--out", default="data/e001")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    year = args.year

    paths = sorted(glob.glob(os.path.join(args.labels, f"*_{year}.parquet")))
    obs, codes, lat, lon, removed, kept = load_labels(paths, year)
    n_hours = obs.shape[1]
    print(f"stations {len(codes)}: {' '.join(codes)}")
    for i, p in enumerate(PARAMS):
        have = np.isfinite(obs[i]).sum(0)
        print(f"{p}: {kept[p]} records kept, {removed[p]} removed by bounds "
              f"{BOUNDS[p]}; station-hours {int(have.sum())}, per station "
              f"min {have.min()} median {int(np.median(have))} max {have.max()}")

    drv = pd.read_parquet(args.drivers).set_index("datetime")
    hours = pd.date_range(f"{year}-01-01", periods=n_hours, freq="h")
    drv = drv.reindex(hours)
    f107_daily = drv.f107.values.reshape(-1, 24)[:, 0]
    print(f"F10.7 daily: {np.isnan(f107_daily).sum()} missing days, "
          f"range {np.nanmin(f107_daily):.1f} to {np.nanmax(f107_daily):.1f}")

    pyiri, fsh, month_of_day = pyiri_shipped(year, lat, lon, f107_daily)
    resid = obs - pyiri
    months = np.repeat([m for _, m in month_of_day], 24)

    def fsh_of_hour(t):
        return fsh[month_of_day[t // 24]][:, t % 24, :]

    summary = {"stations": codes, "removed": removed, "kept": kept}
    for i, p in enumerate(PARAMS):
        r = resid[i][np.isfinite(resid[i])]
        summary[f"{p}_resid"] = {"mean": float(r.mean()), "std": float(r.std()),
                                 "rmse": float(np.sqrt((r ** 2).mean())),
                                 "n": int(r.size)}
        print(f"{p} residual: n {r.size}, mean {r.mean():+.3f}, std {r.std():.3f}, "
              f"rmse {np.sqrt((r ** 2).mean()):.3f}")

    # 1. Decorrelation
    pairs = list(itertools.combinations(range(len(codes)), 2))
    dist = np.array([great_circle(lat[i], lon[i], lat[j], lon[j]) for i, j in pairs])
    storm = (drv.kp.values >= STORM_KP)
    print(f"storm hours (Kp >= {STORM_KP:g}): {int(storm.sum())} of {n_hours}")

    runs = {
        "foF2 residual": (resid[0], MIN_PAIR_HOURS, N_BOOT),
        "foF2 anomaly": (anomaly(resid[0], months), MIN_PAIR_HOURS, N_BOOT),
        "hmF2 residual": (resid[1], MIN_PAIR_HOURS, N_BOOT),
        "foF2 quiet": (np.where(storm[:, None], np.nan, resid[0]), MIN_PAIR_HOURS, 0),
        "foF2 storm": (np.where(storm[:, None], resid[0], np.nan), MIN_STORM_HOURS, 0),
    }
    edges = [0, 1000, 2000, 3000, 5000, 8000, 12000, 20100]
    decor, full = {}, {}
    for name, (R, min_h, boot) in runs.items():
        res = full[name] = decorrelation(R, dist, pairs, min_h, boot=boot)
        line = f"{name}: {res['pairs']} pairs"
        if "L" in res:
            line += f", a {res['a']:.2f}, L {res['L']:,.0f} km"
        if "L_ci" in res:
            line += f" (95% {res['L_ci'][0]:,.0f} to {res['L_ci'][1]:,.0f})"
        print(line)
        u = res["use"]
        cells = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = u & (dist >= lo) & (dist < hi)
            if b.any():
                cells.append(f"{lo // 1000}-{hi // 1000}k: {np.mean(res['r'][b]):+.2f} "
                             f"(n {b.sum()})")
        print("    mean r by distance  " + "; ".join(cells))
        decor[name] = {k: v for k, v in res.items() if k in ("pairs", "a", "L", "L_ci")}
    summary["decorrelation"] = decor
    pd.DataFrame({"a": [codes[i] for i, _ in pairs], "b": [codes[j] for _, j in pairs],
                  "km": dist, "r_resid": full["foF2 residual"]["r"],
                  "hours": full["foF2 residual"]["n"]}
                 ).to_csv(os.path.join(args.out, "pairs_foF2.csv"), index=False)

    L = decor["foF2 residual"].get("L", float("nan"))
    verdict = ("proceed" if L >= CUTS[1] else "marginal" if L >= CUTS[0]
               else "refuted")
    print(f"GATE: foF2 L = {L:,.0f} km -> {verdict}")
    summary["verdict"] = verdict

    # 2. Variance split, foF2
    R = resid[0]
    sse0 = np.nansum(R ** 2)
    bias = np.nanmean(R, 0)
    debiased = R - bias
    print(f"per-station constant removes {1 - np.nansum(debiased ** 2) / sse0:.1%} "
          f"of foF2 MSE (in-sample)")
    split = {"station_constant": float(1 - np.nansum(debiased ** 2) / sse0)}
    for lmax in range(4):
        s_raw, n_raw = loo_skill(R, fsh_of_hour, lmax)
        s_deb, n_deb = loo_skill(debiased, fsh_of_hour, lmax)
        print(f"leave-one-station-out SH lmax {lmax}: removes {s_raw:+.1%} of foF2 "
              f"MSE ({n_raw} points); {s_deb:+.1%} after station constants "
              f"({n_deb} points)")
        split[f"loo_lmax{lmax}"] = {"raw": s_raw, "debiased": s_deb,
                                    "points": n_raw}
    summary["variance_split"] = split

    # 3. dC(t) against drivers, foF2
    lmax, need = 3, 16
    t_fit, C = fit_coefficients(R, fsh_of_hour, lmax, need)
    if t_fit.size < 500:
        print(f"lmax 3 fit: {t_fit.size} hours, under 500, falling back to lmax 2")
        lmax, need = 2, 9
        t_fit, C = fit_coefficients(R, fsh_of_hour, lmax, need)
    print(f"dC fit at lmax {lmax}: {t_fit.size} hours with at least {need} stations")
    if t_fit.size == 0:
        summary["dC"] = {"lmax": lmax, "hours": 0}
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=float)
        print("no hour has enough stations; dC regression skipped")
        return
    ut = t_fit % 24
    harm = np.column_stack([f(2 * np.pi * k * ut / 24) for k in (1, 2)
                            for f in (np.sin, np.cos)])
    d = drv.iloc[t_fit]
    sets = {
        "solar": d[["f107", "f107_81"]].values,
        "geomagnetic": d[["kp", "dst", "ae"]].values,
        "all drivers": d[["f107", "f107_81", "kp", "dst", "ae"]].values,
        "UT only": harm,
        "drivers + UT": np.column_stack([d[["f107", "f107_81", "kp", "dst", "ae"]].values, harm]),
    }
    groups = months[t_fit]
    ok = np.all([np.isfinite(X).all(1) for X in sets.values()], axis=0)
    w = C[ok].var(0)
    reg = {}
    for name, X in sets.items():
        r2 = np.array([cv_r2(X[ok], C[ok, k], groups[ok]) for k in range(C.shape[1])])
        reg[name] = {"l0": float(r2[0]), "weighted": float(np.sum(w * r2) / w.sum())}
        print(f"dC ~ {name:12s}: CV R2 degree 0 {r2[0]:+.3f}, variance-weighted "
              f"over {C.shape[1]} coefficients {reg[name]['weighted']:+.3f}")
    visible = reg["all drivers"]["l0"] >= 0.1
    print(f"driver dependence visible (degree 0 CV R2 >= 0.1): {visible}")
    summary["dC"] = {"lmax": lmax, "hours": int(t_fit.size), "r2": reg,
                     "visible": bool(visible)}

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"wrote {args.out}/summary.json and pairs_foF2.csv")


if __name__ == "__main__":
    main()
