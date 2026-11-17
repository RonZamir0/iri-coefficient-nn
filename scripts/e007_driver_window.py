"""E007: how much driver history the network needs.

Four arms on E005's frozen setup, each with seeds 0, 1 and 2, differing only in
the driver window: W3 (E005's 72 h, 175 inputs), W2 (118), W1 (61) and W0, the
latest values only (7). Each arm takes the newest lags of E005's input blocks,
keeps the 81-day mean and day-of-year, and uses E005's standardization. All
arms train and score on the same hours. The protocol is frozen in
brain/experiments/E007_driver_window.md; this script implements that and
nothing else. It imports E005's functions rather than copying them.

    PYTHONPATH=src python3 scripts/e007_driver_window.py --out data/e007
    PYTHONPATH=src python3 scripts/e007_driver_window.py --smoke --out <scratch>

--smoke runs one seed for 3 epochs per arm and reads out on the validation
hours, never the test hours, to exercise the readout code.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e004_baselines as e4                              # noqa: E402
import e005_first_network as e5                          # noqa: E402
from iricoeff import splits as sp                        # noqa: E402


def window(n_days: int) -> dict:
    """Columns kept per input group for a window of n_days; 0 is latest only."""
    if n_days == 0:
        return {"f107": 1, "f107_81": 1, "kp": 1, "dst": 1, "log1p_ae": 1, "doy": 2}
    return {"f107": n_days + 1, "f107_81": 1, "kp": 8 * n_days, "dst": 24 * n_days,
            "log1p_ae": 24 * n_days, "doy": 2}


ARMS = {"W3": window(3), "W2": window(2), "W1": window(1), "W0": window(0)}
N_IN = {"W3": 175, "W2": 118, "W1": 61, "W0": 7}
E005_W3_MEDIAN = {0: 0.851, 1: 0.839, 2: 0.852}
PAIRS = (("W3", "W0"), ("W3", "W2"), ("W2", "W1"), ("W1", "W0"))


def arm_columns(groups, keep: dict):
    """The first keep[g] columns of each group g; E005's lags run newest first."""
    cols = np.zeros(groups.size, bool)
    for k, n in keep.items():
        idx = np.flatnonzero(groups == k)
        if idx.size < n:
            raise ValueError(f"group {k} has {idx.size} columns, need {n}")
        cols[idx[:n]] = True
    return cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--out", default="data/e007")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    t_start = time.time()

    inv = json.load(open(args.stations))
    usable = sorted((s for s in inv if s.get("lat") is not None
                     and s.get("cycle", 0) >= 9), key=lambda s: s["ursi"])
    codes = [s["ursi"] for s in usable]
    lat = np.array([s["lat"] for s in usable])
    lon = np.array([s["lon"] for s in usable])
    spec = sp.load(args.splits)

    log("loading labels, PyIRI and the basis")
    hours, obs, pyiri, fsh = e5.load_all_with_basis(args.labels, codes, lat, lon,
                                                    args.drivers)
    R = obs - pyiri
    log(f"stations {len(codes)}, hours {hours.size}, load {time.time() - t_start:.0f} s")

    # E005's sanity checks, unchanged
    ok = True
    y15 = hours.year == 2015
    have_2015 = [i for i, c in enumerate(codes)
                 if os.path.exists(os.path.join(args.labels, f"{c}_2015.parquet"))]
    for i, p in enumerate(g.PARAMS):
        r = R[i][y15][:, have_2015]
        r = r[np.isfinite(r)]
        rmse = float(np.sqrt((r ** 2).mean()))
        match = r.size == e4.E002[p][0] and round(rmse, 3) == e4.E002[p][1]
        ok &= match
        log(f"check 2015 rung 0 {p}: n {r.size}, rmse {rmse:.3f} against E002 "
            f"n {e4.E002[p][0]}, rmse {e4.E002[p][1]} -> {'match' if match else 'MISMATCH'}")
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    fit4 = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    test4 = np.broadcast_to((lab == sp.TEST)[:, None], lt.shape)
    for i, p in enumerate(g.PARAMS):
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit4, lt)
        for k, want in e5.E004_YEAR[p].items():
            r, n, _ = e5.per_station_rmse(R[i] - e4.offset(k, g1, o2, o3, lt), test4)
            med = round(float(np.median(r[n >= e5.MIN_SCORED])), 3)
            match = med == want
            ok &= match
            log(f"check E004 year rung {k} {p}: median {med:.3f} against {want:.3f} "
                f"-> {'match' if match else 'MISMATCH'}")
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check F_SH mode 0: max |value - 1| {m0:.2e}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")

    # E005's inputs, hours and standardization, shared by every arm
    X_raw, groups = e5.driver_features(args.drivers, hours)
    have_pyiri = np.isfinite(pyiri).all((0, 2))
    valid = np.isfinite(X_raw).all(1) & have_pyiri
    any_label = np.isfinite(R).any((0, 2))
    tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_label)
    va = np.flatnonzero(valid & (lab == sp.VAL) & any_label)
    te = np.flatnonzero(valid & (lab == sp.TEST))
    for name, L in (("train", sp.TRAIN), ("val", sp.VAL), ("test", sp.TEST)):
        log(f"{name}: {int((lab == L).sum())} hours, "
            f"{int(((lab == L) & ~valid).sum())} dropped for missing inputs or PyIRI")
    X_all, stats = e5.standardize(X_raw, groups, tr)

    fit = np.zeros(lt.shape, bool)
    fit[tr] = True
    sd = np.array([np.nanstd(R[i][fit]) for i in range(len(g.PARAMS))])
    log("D6 scale, PyIRI residual SD over train cells: "
        + ", ".join(f"{p} {s:.3f}" for p, s in zip(g.PARAMS, sd)))

    Rt = torch.from_numpy(np.ascontiguousarray(R.transpose(1, 0, 2)).astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - e5.YEARS[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    var = torch.tensor(sd ** 2, dtype=torch.float32)

    Xs = {}
    for arm, keep in ARMS.items():
        cols = arm_columns(groups, keep)
        Xs[arm] = torch.from_numpy(X_all[:, cols].astype(np.float32))
        n_in = Xs[arm].shape[1]
        ok_n = n_in == N_IN[arm]
        log(f"check arm {arm} inputs: {n_in} against {N_IN[arm]} -> "
            f"{'match' if ok_n else 'MISMATCH'}; groups "
            + ", ".join(f"{k} {int((groups[cols] == k).sum())}"
                        for k in pd.unique(groups[cols])))
        if not ok_n:
            sys.exit("input count wrong; stop")
        torch.manual_seed(0)
        c0 = e5.correction(e5.Net(n_in, sd), Xs[arm], F_of, te)
        log(f"check untrained arm {arm}: max |correction| on test hours "
            f"{np.abs(c0).max():.2e}")
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")
    # the newest lags: W0's Dst column equals W3's first Dst column, and so on
    w0 = X_all[:, arm_columns(groups, ARMS["W0"])]
    first = np.array([np.flatnonzero(groups == k)[0] for k in ARMS["W0"]
                      for _ in range(ARMS["W0"][k])])
    first[-1] += 1                                                   # doy cos
    same = np.array_equal(w0[valid], X_all[valid][:, first])
    log(f"check W0 columns are the newest lag of each block -> "
        f"{'match' if same else 'MISMATCH'}")
    if not same:
        sys.exit("window columns wrong; stop")

    seeds = e5.SEEDS[:1] if args.smoke else e5.SEEDS
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    nets, info = {}, {}
    for arm in ARMS:
        for seed in seeds:
            t0 = time.time()
            log(f"arm {arm}")
            net, best_ep, curve = e5.train(seed, Xs[arm], F_of, Rt, tr, va, var, sd,
                                           epochs, log)
            nets[arm, seed] = net
            info[f"{arm} {seed}"] = {"best_epoch": best_ep,
                                     "epochs_run": curve[-1]["epoch"],
                                     "best_val": min(c["val"] for c in curve),
                                     "minutes": (time.time() - t0) / 60}
            pd.DataFrame(curve).to_csv(
                os.path.join(args.out, f"curve_{arm}_seed{seed}.csv"), index=False)
            torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                        "groups": groups[arm_columns(groups, ARMS[arm])].tolist(),
                        "codes": codes, "scale": sd.tolist()},
                       os.path.join(args.out, f"model_{arm}_seed{seed}.pt"))
    for arm in ARMS:
        log(f"VAL arm {arm}: best validation loss by seed "
            + ", ".join(f"{info[f'{arm} {s}']['best_val']:.4f}" for s in seeds))

    # readout: test hours, or validation hours in a smoke run
    rows_out = va if args.smoke else te
    tag = "SMOKE on validation hours, not a result" if args.smoke else "test hours"
    log(f"readout on {tag}")
    score = np.zeros(lt.shape, bool)
    score[rows_out] = True
    units = {"foF2": "MHz", "hmF2": "km"}
    if args.smoke:
        years = {"all": np.ones(hours.size, bool)}
    else:
        years = {"all": np.ones(hours.size, bool), "2014": hours.year == 2014,
                 "2019": hours.year == 2019}
    corr = {key: e5.correction(n, Xs[key[0]], F_of, rows_out) for key, n in nets.items()}
    rows, summary = [], {}
    for i, p in enumerate(g.PARAMS):
        g1, o2, o3, fell = e4.fit_offsets(R[i], fit, lt)
        base = {k: R[i] - e4.offset(k, g1, o2, o3, lt) for k in e5.RUNGS}
        for s in seeds:
            errs = dict(base)
            for arm in ARMS:
                e = R[i].copy()
                e[rows_out] -= corr[arm, s][:, i, :]
                errs[arm] = e
            for yname, ymask in years.items():
                sc = score & ymask[:, None]
                rm, bs, ns = {}, {}, None
                for k, e in errs.items():
                    rm[k], ns, bs[k] = e5.per_station_rmse(e, sc)
                summary[f"seed {s} {p} {yname}"] = e5.summarize(rm, ns, list(rm))
                for k in rm:
                    for c in range(len(codes)):
                        rows.append({"seed": s, "param": p, "years": yname,
                                     "station": codes[c], "model": k, "n": int(ns[c]),
                                     "rmse": float(rm[k][c]) if ns[c] else np.nan,
                                     "bias": float(bs[k][c]) if ns[c] else np.nan})
        summary[f"{p} rung fallbacks"] = fell

    for p in g.PARAMS:
        for s in seeds:
            for yname in years:
                e5.print_block(f"seed {s} {p} {yname}", summary[f"seed {s} {p} {yname}"],
                               units[p])

    if not args.smoke:
        for s in seeds:
            got = round(summary[f"seed {s} foF2 all"]["W3"]["median"], 3)
            log(f"check arm W3 seed {s} foF2 median {got:.3f} against E005 "
                f"{E005_W3_MEDIAN[s]:.3f} -> "
                f"{'match' if got == E005_W3_MEDIAN[s] else 'MISMATCH, reported'}")

    verdict = {}
    for p in g.PARAMS:
        for yname in years:
            r0 = []
            for s in seeds:
                x = summary[f"seed {s} {p} {yname}"]
                n = x["scored"]
                r0.append(x["W0"]["share_rung0"] / x["W3"]["share_rung0"])
                print(f"SHARE {p} {yname} seed {s}: "
                      + ", ".join(f"{a} {x[a]['share_rung0']:.3f}" for a in ARMS)
                      + f"; R_0 {r0[-1]:.3f}; "
                      + ", ".join(f"{a} beats {b} at {x[a]['beats_' + b]}"
                                  for a, b in PAIRS) + f" of {n}")
            k = e5.k_needed(n)
            counts = {(a, b): [summary[f"seed {s} {p} {yname}"][a]["beats_" + b]
                               for s in seeds] for a, b in PAIRS}
            w = counts["W3", "W0"]
            out = ("holds" if sum(v >= k for v in w) >= 2
                   else "refuted" if sum(v <= n / 2 for v in w) >= 2
                   else "inconclusive")
            R0 = float(np.median(r0))
            verdict[f"{p} {yname}"] = {"outcome": out, "R_0": R0,
                                       "counts": {f"{a} beats {b}": v
                                                  for (a, b), v in counts.items()}}
            tag = "HYPOTHESIS" if (p == "foF2" and yname == "all") else "SECONDARY"
            print(f"{tag} {p} {yname}: W3 beats W0 at {w} of {n} (need {k}) -> {out}; "
                  f"R_0 {R0:.3f} (median of seeds); "
                  + "; ".join(f"{a} beats {b} at {v}" for (a, b), v in counts.items()
                              if (a, b) != ("W3", "W0")))

        for arm in ("W2", "W1", "W0"):
            passes, refutes = 0, 0
            for s in seeds:
                x = summary[f"seed {s} {p} all"]
                n, net, r2 = x["scored"], x[arm], x["2"]
                k = e5.k_needed(n)
                passes += net["median"] < r2["median"] and net["beats_2"] >= k
                refutes += net["beats_2"] <= n / 2
                print(f"RULE {p} arm {arm} seed {s}: median {net['median']:.3f} vs "
                      f"rung 2 {r2['median']:.3f}, beats rung 2 at {net['beats_2']} "
                      f"of {n} (need {k})")
            res = ("holds" if passes >= 2 else "refuted" if refutes >= 2
                   else "inconclusive")
            verdict[f"{p} arm {arm} vs rung 2"] = res
            print(f"E005 RULE {p} arm {arm} vs rung 2: {passes} of {len(seeds)} "
                  f"seeds pass -> {res}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "training": info,
                   "smoke": args.smoke, "scale": dict(zip(g.PARAMS, sd.tolist())),
                   "input_stats": stats}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
