"""E009: a network that treats G1 events as storms.

E008's storm-split setup with the G1 split of splits/g1_v1.json (D13) in place
of v1's Dst storm split: two arms, D (D12's 61 inputs) and NG (no Kp, Dst or
AE, 5 inputs), seeds 0, 1 and 2, trained outside 88 held-out G1 events,
early-stopped on 30 and scored on 58 against rungs 0 to 3. E008's Dst-split
numbers are printed beside these for observation only. The protocol is frozen
in brain/experiments/E009_g1_storms.md; this script implements that and
nothing else. It imports E005's, E007's and E008's functions.

    PYTHONPATH=src python3 scripts/e009_g1_storms.py --out data/e009
    PYTHONPATH=src python3 scripts/e009_g1_storms.py --smoke --out <scratch>

--smoke runs one seed for 3 epochs per arm, logs no test loss, and reads out on
the validation storms, never the test storms. Training curves go to
brain/experiments/training/ (the --out folder in a smoke run).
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
import e007_driver_window as e7                          # noqa: E402
import e008_activity_classes as e8                       # noqa: E402
from training_plots import plot_training                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402

MIN_N = e4.MIN_SCORED["storm"]
G1_COUNTS = {"events": 175, sp.TRAIN: 87, sp.VAL: 30, sp.TEST: 58}
G1_HOURS = {sp.TRAIN: 76178, sp.VAL: 2865, sp.TEST: 5626, sp.GAP: 11763}
TITLE = "trained outside 88 G1 storms (Kp 5 or more), tested on 58 others"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--g1", default="splits/g1_v1.json")
    ap.add_argument("--e008", default="data/e008/summary.json")
    ap.add_argument("--out", default="data/e009")
    ap.add_argument("--plots", default=None,
                    help="training-curve folder; brain/experiments/training, or --out in a smoke run")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plots = args.plots or (args.out if args.smoke else "brain/experiments/training")
    torch.set_num_threads(os.cpu_count() or 1)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    t_start = time.time()
    pre = "SMOKE " if args.smoke else ""

    inv = json.load(open(args.stations))
    usable = sorted((s for s in inv if s.get("lat") is not None
                     and s.get("cycle", 0) >= 9), key=lambda s: s["ursi"])
    codes = [s["ursi"] for s in usable]
    lat = np.array([s["lat"] for s in usable])
    lon = np.array([s["lon"] for s in usable])
    spec = sp.load(args.splits)
    g1 = sp.load(args.g1)

    log("loading labels, PyIRI and the basis")
    hours, obs, pyiri, fsh = e5.load_all_with_basis(args.labels, codes, lat, lon,
                                                    args.drivers)
    R = obs - pyiri
    log(f"stations {len(codes)}, hours {hours.size}, load {time.time() - t_start:.0f} s")
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)

    # E005's and E008's sanity checks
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
    for axis, want_all, min_n in (("year", e5.E004_YEAR, e4.MIN_SCORED["year"]),
                                  ("storm", e8.E004_STORM, MIN_N)):
        lab4 = sp.time_labels(spec, axis, hours).to_numpy()
        fit4 = np.broadcast_to((lab4 == sp.TRAIN)[:, None], lt.shape)
        test4 = np.broadcast_to((lab4 == sp.TEST)[:, None], lt.shape)
        for i, p in enumerate(g.PARAMS):
            g1o, o2, o3, _ = e4.fit_offsets(R[i], fit4, lt)
            for k, want in want_all[p].items():
                r, n, _ = e5.per_station_rmse(R[i] - e4.offset(k, g1o, o2, o3, lt), test4)
                med = round(float(np.median(r[n >= min_n])), 3)
                match = med == want
                ok &= match
                log(f"check E004 {axis} rung {k} {p}: median {med:.3f} against "
                    f"{want:.3f} -> {'match' if match else 'MISMATCH'}")
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check F_SH mode 0: max |value - 1| {m0:.2e}")

    # the G1 split, against the counts frozen in the record
    kp = pd.read_parquet(args.drivers).set_index("datetime").kp.reindex(hours)
    peaks = e8.kp_events(kp, e8.G1_KP)
    in_file = sorted(pd.Timestamp(s["t_min"]) for s in g1["storms"])
    got = {"events": len(g1["storms"]),
           **{k: sum(s["split"] == k for s in g1["storms"]) for k in (sp.TRAIN, sp.VAL, sp.TEST)}}
    match = got == G1_COUNTS and in_file == sorted(peaks)
    ok &= match
    log(f"check G1 split events: {got} against {G1_COUNTS}, peaks recomputed from Kp "
        f"{'equal' if in_file == sorted(peaks) else 'DIFFER'} -> {'match' if match else 'MISMATCH'}")
    lab = sp.time_labels(g1, "storm", hours).to_numpy()
    got_h = {k: int((lab == k).sum()) for k in G1_HOURS}
    match = got_h == G1_HOURS
    ok &= match
    log(f"check G1 split hours: {got_h} against {G1_HOURS} -> "
        f"{'match' if match else 'MISMATCH'}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")

    # inputs, hours and standardization, as E008
    X_raw, groups = e5.driver_features(args.drivers, hours)
    cols_d = e7.arm_columns(groups, e8.ARMS["D"])
    gd = groups[cols_d]
    sub = {"D": np.ones(gd.size, bool), "NG": e7.arm_columns(gd, e8.ARMS["NG"])}
    for arm in e8.ARMS:
        n_in = int(sub[arm].sum())
        log(f"check arm {arm} inputs: {n_in} against {e8.N_IN[arm]} -> "
            f"{'match' if n_in == e8.N_IN[arm] else 'MISMATCH'}")
        if n_in != e8.N_IN[arm]:
            sys.exit("input count wrong; stop")
    have_pyiri = np.isfinite(pyiri).all((0, 2))
    valid = np.isfinite(X_raw[:, cols_d]).all(1) & have_pyiri
    any_label = np.isfinite(R).any((0, 2))
    tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_label)
    va = np.flatnonzero(valid & (lab == sp.VAL) & any_label)
    te = np.flatnonzero(valid & (lab == sp.TEST))
    for name, L in (("train", sp.TRAIN), ("val", sp.VAL), ("test", sp.TEST)):
        log(f"G1 {name}: {int((lab == L).sum())} hours, "
            f"{int(((lab == L) & ~valid).sum())} dropped for missing inputs or PyIRI")
    Xd, stats = e5.standardize(X_raw[:, cols_d], gd, tr)
    X = {arm: torch.from_numpy(Xd[:, sub[arm]].astype(np.float32)) for arm in e8.ARMS}
    fit = np.zeros(lt.shape, bool)
    fit[tr] = True
    sd = np.array([np.nanstd(R[i][fit]) for i in range(len(g.PARAMS))])
    var = torch.tensor(sd ** 2, dtype=torch.float32)
    log("G1 D6 scale, PyIRI residual SD over train cells: "
        + ", ".join(f"{p} {s:.3f}" for p, s in zip(g.PARAMS, sd)))

    Rt = torch.from_numpy(np.ascontiguousarray(R.transpose(1, 0, 2)).astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - e5.YEARS[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    for arm in e8.ARMS:
        torch.manual_seed(0)
        c0 = e5.correction(e5.Net(X[arm].shape[1], sd), X[arm], F_of, te)
        log(f"check untrained arm {arm}: max |correction| on test hours "
            f"{np.abs(c0).max():.2e}")
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")

    seeds = e5.SEEDS[:1] if args.smoke else e5.SEEDS
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    monitor = {"train": tr} if args.smoke else {"train": tr, "test": te}
    nets, info = {}, {}
    for arm in e8.ARMS:
        curves = {}
        for seed in seeds:
            t0 = time.time()
            log(f"arm {arm}")
            net, best_ep, curve = e5.train(seed, X[arm], F_of, Rt, tr, va, var, sd,
                                           epochs, log, monitor=monitor)
            nets[arm, seed] = net
            info[f"{arm} {seed}"] = {"best_epoch": best_ep,
                                     "epochs_run": curve[-1]["epoch"],
                                     "best_val": min(c["val"] for c in curve),
                                     "minutes": (time.time() - t0) / 60}
            curves[f"seed {seed}"] = pd.DataFrame(curve)
            curves[f"seed {seed}"].to_csv(
                os.path.join(args.out, f"curve_{arm}_seed{seed}.csv"), index=False)
            torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                        "groups": gd[sub[arm]].tolist(), "codes": codes,
                        "scale": sd.tolist()},
                       os.path.join(args.out, f"model_{arm}_seed{seed}.pt"))
        png = os.path.join(plots, f"E009_{arm}.png")
        plot_training(curves, f"E009, {e8.ARM_TITLE[arm]}\n{TITLE}"
                      + (" (smoke)" if args.smoke else ""), png)
        log(f"wrote {png}")
        log(f"VAL arm {arm}: best validation loss by seed "
            + ", ".join(f"{info[f'{arm} {s}']['best_val']:.4f}" for s in seeds)
            + "; best epoch " + ", ".join(str(info[f"{arm} {s}"]["best_epoch"])
                                          for s in seeds))

    # readout: held-out G1 storms, or the validation storms in a smoke run
    rows_out = va if args.smoke else te
    log("readout on " + ("SMOKE validation storms, not a result" if args.smoke
                         else "test storms"))
    score = np.zeros(lt.shape, bool)
    score[rows_out] = True
    held = sp.VAL if args.smoke else sp.TEST
    held_peaks = [pd.Timestamp(s["t_min"]) for s in g1["storms"] if s["split"] == held]
    _, unit = e8.windows(hours, held_peaks, *g1["storm_window_hours"])
    units = {"foF2": "MHz", "hmF2": "km"}
    corr = {key: e5.correction(n, X[key[0]], F_of, rows_out) for key, n in nets.items()}
    rows, summary, boots, verdict, st = [], {}, {}, {}, {}
    for i, p in enumerate(g.PARAMS):
        g1o, o2, o3, fell = e4.fit_offsets(R[i], fit, lt)
        base = {k: R[i] - e4.offset(k, g1o, o2, o3, lt) for k in e5.RUNGS}
        summary[f"{p} rung fallbacks"] = fell
        for s in seeds:
            errs = dict(base)
            for arm in e8.ARMS:
                e = R[i].copy()
                e[rows_out] -= corr[arm, s][:, i, :]
                errs[arm] = e
            rm, bs, ns = {}, {}, None
            for k, e in errs.items():
                rm[k], ns, bs[k] = e5.per_station_rmse(e, score)
            key = f"seed {s} {p}"
            summary[key] = e5.summarize(rm, ns, list(rm), MIN_N)
            st[key] = (rm, ns)
            for k in rm:
                for c in range(len(codes)):
                    rows.append({"seed": s, "param": p, "station": codes[c], "model": k,
                                 "n": int(ns[c]),
                                 "rmse": float(rm[k][c]) if ns[c] else np.nan,
                                 "bias": float(bs[k][c]) if ns[c] else np.nan})
            for arm in e8.ARMS:
                ci, nu = e8.boot_share(errs[arm], errs[0], rows_out, unit[rows_out], MIN_N)
                boots[f"seed {s} {p} {arm}"] = {"ci": ci, "units": nu}

    for p in g.PARAMS:
        for s in seeds:
            e5.print_block(f"seed {s} {p}", summary[f"seed {s} {p}"], units[p])

    e008 = json.load(open(args.e008))["summary"] if os.path.exists(args.e008) else None
    for p in g.PARAMS:
        for s in seeds:
            rm, ns = st[f"seed {s} {p}"]
            okc = ns >= MIN_N
            sh = {a: 1 - (rm[a][okc] / rm[0][okc]) ** 2 for a in e8.ARMS}
            x = summary[f"seed {s} {p}"]
            print(f"{pre}G1 STORMS {p} seed {s}: {int(okc.sum())} stations; rung 0 median "
                  f"{x['0']['median']:.3f} {units[p]}; " + "; ".join(
                      f"{a} median {x[a]['median']:.3f}, share {np.median(sh[a]):+.3f} "
                      f"[{boots[f'seed {s} {p} {a}']['ci'][0]:+.3f}, "
                      f"{boots[f'seed {s} {p} {a}']['ci'][1]:+.3f}] over "
                      f"{boots[f'seed {s} {p} {a}']['units']} storms, reduction "
                      f"{np.median(rm[0][okc] - rm[a][okc]):.3f} {units[p]}"
                      for a in e8.ARMS)
                  + f"; D beats NG at {x['D']['beats_NG']}, median share_D - share_NG "
                  f"{np.median(sh['D'] - sh['NG']):+.3f}")
            if e008:
                y = e008[f"storm seed {s} {p} Dst all"]
                print(f"{pre}E008 DST STORMS {p} seed {s}, for observation: "
                      f"{y['scored']} stations; rung 0 median {y['0']['median']:.3f}; "
                      f"D median {y['D']['median']:.3f}, share {y['D']['share_rung0']:+.3f}; "
                      f"NG share {y['NG']['share_rung0']:+.3f}; D beats rung 0 at "
                      f"{y['D']['beats_0']}")

    for p in g.PARAMS:
        passes, refutes, r2 = 0, 0, 0
        for s in seeds:
            x = summary[f"seed {s} {p}"]
            n, d, k = x["scored"], x["D"], e5.k_needed(x["scored"])
            passed = d["median"] < x["0"]["median"] and d["beats_0"] >= k
            passes += passed
            refutes += d["beats_0"] <= n / 2
            r2 += d["median"] < x["2"]["median"] and d["beats_2"] >= k
            print(f"{pre}RULE {p} seed {s}: D median {d['median']:.3f} vs rung 0 "
                  f"{x['0']['median']:.3f}, beats rung 0 at {d['beats_0']} of {n} "
                  f"(need {k}) -> {'pass' if passed else 'no pass'}; vs rung 2 median "
                  f"{x['2']['median']:.3f}, beats it at {d['beats_2']}; beats rung 1 at "
                  f"{d['beats_1']}, rung 3 at {d['beats_3']}")
        out = "holds" if passes >= 2 else "refuted" if refutes >= 2 else "inconclusive"
        verdict[p] = {"outcome": out, "passes": passes, "E005 rule vs rung 2 passes": r2}
        tag = pre + ("HYPOTHESIS" if p == "foF2" else "SECONDARY")
        print(f"{tag} {p}: {passes} of {len(seeds)} seeds pass -> {out}; E005's rule "
              f"against rung 2 passes in {r2} of {len(seeds)}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "bootstrap": boots,
                   "training": info, "smoke": args.smoke}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
