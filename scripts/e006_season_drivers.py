"""E006: seasonal against driver skill, by dropping inputs from E005's network.

Three arms on E005's frozen setup, each with seeds 0, 1 and 2: F, the full 175
inputs; D, drivers only, without day-of-year; S, day-of-year only. All arms
train and score on the same hours. The protocol is frozen in
brain/experiments/E006_season_drivers.md; this script implements that and
nothing else. It imports E005's functions rather than copying them.

    PYTHONPATH=src python3 scripts/e006_season_drivers.py --out data/e006
    PYTHONPATH=src python3 scripts/e006_season_drivers.py --smoke --out data/e006_smoke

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

ARMS = {"F": None, "D": "doy_out", "S": "doy_only"}
N_IN = {"F": 175, "D": 173, "S": 2}
E005_F_MEDIAN = {0: 0.851, 1: 0.839, 2: 0.852}
HOLD, REFUTE = 0.8, 0.5


def arm_columns(groups, arm):
    if arm == "F":
        return np.ones(groups.size, bool)
    if arm == "D":
        return groups != "doy"
    return groups == "doy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--out", default="data/e006")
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

    # E005's inputs and hours, shared by every arm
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
    for arm in ARMS:
        cols = arm_columns(groups, arm)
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
                                     "minutes": (time.time() - t0) / 60}
            pd.DataFrame(curve).to_csv(
                os.path.join(args.out, f"curve_{arm}_seed{seed}.csv"), index=False)
            torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                        "groups": groups[arm_columns(groups, arm)].tolist(),
                        "codes": codes, "scale": sd.tolist()},
                       os.path.join(args.out, f"model_{arm}_seed{seed}.pt"))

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
            got = round(summary[f"seed {s} foF2 all"]["F"]["median"], 3)
            log(f"check arm F seed {s} foF2 median {got:.3f} against E005 "
                f"{E005_F_MEDIAN[s]:.3f} -> "
                f"{'match' if got == E005_F_MEDIAN[s] else 'MISMATCH, reported'}")

    verdict = {}
    for p in g.PARAMS:
        for yname in years:
            rd, rs, f_d, f_s = [], [], [], []
            for s in seeds:
                x = summary[f"seed {s} {p} {yname}"]
                n, sf = x["scored"], x["F"]["share_rung0"]
                rd.append(x["D"]["share_rung0"] / sf)
                rs.append(x["S"]["share_rung0"] / sf)
                f_d.append(x["F"]["beats_D"])
                f_s.append(x["F"]["beats_S"])
                print(f"SHARE {p} {yname} seed {s}: F {sf:.3f}, D "
                      f"{x['D']['share_rung0']:.3f}, S {x['S']['share_rung0']:.3f}; "
                      f"R_D {rd[-1]:.3f}, R_S {rs[-1]:.3f}; F beats D at {f_d[-1]} "
                      f"and S at {f_s[-1]} of {n}")
            k = e5.k_needed(n)
            R_D, R_S = float(np.median(rd)), float(np.median(rs))
            size = ("holds" if R_D >= HOLD else "refuted" if R_D <= REFUTE
                    else "mixed")
            sig = sum(v >= k for v in f_d)
            none = sum(v <= n / 2 for v in f_d)
            doy = ("adds significant skill" if sig >= 2 else "adds none" if none >= 2
                   else "inconclusive")
            verdict[f"{p} {yname}"] = {"R_D": R_D, "R_S": R_S,
                                       "overlap": R_D + R_S - 1, "size": size,
                                       "doy": doy}
            tag = "HYPOTHESIS" if (p == "foF2" and yname == "all") else "SECONDARY"
            print(f"{tag} {p} {yname}: R_D {R_D:.3f} (median of seeds) -> {size}; "
                  f"R_S {R_S:.3f}, overlap {R_D + R_S - 1:+.3f}; day-of-year "
                  f"{doy} (F beats D at {f_d} of {n}, need {k})")

        for arm in ("D", "S"):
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
            out = ("holds" if passes >= 2 else "refuted" if refutes >= 2
                   else "inconclusive")
            verdict[f"{p} arm {arm} vs rung 2"] = out
            print(f"E005 RULE {p} arm {arm} vs rung 2: {passes} of {len(seeds)} "
                  f"seeds pass -> {out}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "training": info,
                   "smoke": args.smoke, "scale": dict(zip(g.PARAMS, sd.tolist())),
                   "input_stats": stats}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
