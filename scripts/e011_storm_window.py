"""E011: driver history during storms.

E007's four windows, W3 (72 h, 175 inputs), W2 (118), W1 (61, D12) and W0
(latest values, 7), trained on the G1 storm split of splits/g1_v1.json (D13,
D14) with E009's setup, seeds 0, 1 and 2, and scored on the 58 held-out G1
storms, overall and by storm phase. As E007, every arm uses the same hours
(all 175 inputs present) and one standardization over 72 h of lags. The
protocol is frozen in brain/experiments/E011_storm_window.md; this script
implements that and nothing else. It imports E005's, E007's, E008's and
E009's functions.

    PYTHONPATH=src python3 scripts/e011_storm_window.py --out data/e011
    PYTHONPATH=src python3 scripts/e011_storm_window.py --smoke --out <scratch>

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
import e009_g1_storms as e9                              # noqa: E402
from training_plots import plot_training                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402

MIN_N = e4.MIN_SCORED["storm"]
ARMS = e7.ARMS
N_IN = e7.N_IN
ARM_TITLE = {"W3": "network, 3 days of driver history",
             "W2": "network, 2 days of driver history",
             "W1": "network, 1 day of driver history",
             "W0": "network, latest driver values only"}
TITLE = "trained outside 88 G1 storms (Kp 5 or more), tested on 58 others"
PAIRS = (("W3", "W1"), ("W3", "W0"), ("W3", "W2"), ("W2", "W1"), ("W1", "W0"))
PHASES = {"before": (-24, 0), "day1": (0, 24), "recovery": (24, 72)}
E009_D_MEDIAN = {"foF2": {0: 0.956, 1: 0.945, 2: 0.937}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--g1", default="splits/g1_v1.json")
    ap.add_argument("--out", default="data/e011")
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

    # E005's, E008's and E009's sanity checks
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

    kp = pd.read_parquet(args.drivers).set_index("datetime").kp.reindex(hours)
    peaks = e8.kp_events(kp, e8.G1_KP)
    in_file = sorted(pd.Timestamp(s["t_min"]) for s in g1["storms"])
    got = {"events": len(g1["storms"]),
           **{k: sum(s["split"] == k for s in g1["storms"]) for k in (sp.TRAIN, sp.VAL, sp.TEST)}}
    match = got == e9.G1_COUNTS and in_file == sorted(peaks)
    ok &= match
    log(f"check G1 split events: {got} against {e9.G1_COUNTS}, peaks recomputed from Kp "
        f"{'equal' if in_file == sorted(peaks) else 'DIFFER'} -> {'match' if match else 'MISMATCH'}")
    lab = sp.time_labels(g1, "storm", hours).to_numpy()
    got_h = {k: int((lab == k).sum()) for k in e9.G1_HOURS}
    match = got_h == e9.G1_HOURS
    ok &= match
    log(f"check G1 split hours: {got_h} against {e9.G1_HOURS} -> "
        f"{'match' if match else 'MISMATCH'}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")

    # inputs, hours and standardization, as E007, on the G1 split
    X_raw, groups = e5.driver_features(args.drivers, hours)
    have_pyiri = np.isfinite(pyiri).all((0, 2))
    valid = np.isfinite(X_raw).all(1) & have_pyiri
    cols_w1 = e7.arm_columns(groups, ARMS["W1"])
    valid_w1 = np.isfinite(X_raw[:, cols_w1]).all(1) & have_pyiri
    any_label = np.isfinite(R).any((0, 2))
    tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_label)
    va = np.flatnonzero(valid & (lab == sp.VAL) & any_label)
    te = np.flatnonzero(valid & (lab == sp.TEST))
    for name, L in (("train", sp.TRAIN), ("val", sp.VAL), ("test", sp.TEST)):
        log(f"G1 {name}: {int((lab == L).sum())} hours, "
            f"{int(((lab == L) & ~valid).sum())} dropped for missing inputs or PyIRI, "
            f"of which {int(((lab == L) & valid_w1 & ~valid).sum())} E009 kept")
    X_all, stats = e5.standardize(X_raw, groups, tr)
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

    Xs = {}
    for arm, keep in ARMS.items():
        cols = e7.arm_columns(groups, keep)
        Xs[arm] = torch.from_numpy(X_all[:, cols].astype(np.float32))
        n_in = Xs[arm].shape[1]
        ok_n = n_in == N_IN[arm]
        log(f"check arm {arm} inputs: {n_in} against {N_IN[arm]} -> "
            f"{'match' if ok_n else 'MISMATCH'}")
        if not ok_n:
            sys.exit("input count wrong; stop")
        torch.manual_seed(0)
        c0 = e5.correction(e5.Net(n_in, sd), Xs[arm], F_of, te)
        log(f"check untrained arm {arm}: max |correction| on test hours "
            f"{np.abs(c0).max():.2e}")
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")
    w0 = X_all[:, e7.arm_columns(groups, ARMS["W0"])]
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
    monitor = {"train": tr} if args.smoke else {"train": tr, "test": te}
    nets, info = {}, {}
    for arm in ARMS:
        curves = {}
        for seed in seeds:
            t0 = time.time()
            log(f"arm {arm}")
            net, best_ep, curve = e5.train(seed, Xs[arm], F_of, Rt, tr, va, var, sd,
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
                        "groups": groups[e7.arm_columns(groups, ARMS[arm])].tolist(),
                        "codes": codes, "scale": sd.tolist()},
                       os.path.join(args.out, f"model_{arm}_seed{seed}.pt"))
        png = os.path.join(plots, f"E011_{arm}.png")
        plot_training(curves, f"{ARM_TITLE[arm]}\n{TITLE}"
                      + (" (smoke)" if args.smoke else ""), png)
        log(f"wrote {png}")
    for arm in ARMS:
        log(f"VAL arm {arm}: best validation loss by seed "
            + ", ".join(f"{info[f'{arm} {s}']['best_val']:.4f}" for s in seeds)
            + "; best epoch " + ", ".join(str(info[f"{arm} {s}"]["best_epoch"])
                                          for s in seeds))

    # readout: held-out G1 storms, or the validation storms in a smoke run
    rows_out = va if args.smoke else te
    log("readout on " + ("SMOKE validation storms, not a result" if args.smoke
                         else "test storms"))
    held = sp.VAL if args.smoke else sp.TEST
    held_peaks = [pd.Timestamp(s["t_min"]) for s in g1["storms"] if s["split"] == held]
    _, unit = e8.windows(hours, held_peaks, *g1["storm_window_hours"])
    lag = np.full(hours.size, np.nan)
    inu = unit >= 0
    lag[inu] = ((hours[inu] - pd.DatetimeIndex(np.array(held_peaks)[unit[inu]]))
                / pd.Timedelta(hours=1)).to_numpy()
    in_rows = np.zeros(hours.size, bool)
    in_rows[rows_out] = True
    phases = {"all": in_rows}
    for ph, (a, b) in PHASES.items():
        hi = (lag <= b) if ph == "recovery" else (lag < b)
        phases[ph] = in_rows & (lag >= a) & hi
    log("readout hours by phase: " + ", ".join(f"{k} {int(m.sum())}"
                                                 for k, m in phases.items())
        + f"; rows without a containing peak {int((in_rows & ~inu).sum())}")

    units = {"foF2": "MHz", "hmF2": "km"}
    corr = {key: e5.correction(n, Xs[key[0]], F_of, rows_out) for key, n in nets.items()}
    rows, summary, boots, verdict, dshare = [], {}, {}, {}, {}
    for i, p in enumerate(g.PARAMS):
        g1o, o2, o3, fell = e4.fit_offsets(R[i], fit, lt)
        base = {k: R[i] - e4.offset(k, g1o, o2, o3, lt) for k in e5.RUNGS}
        summary[f"{p} rung fallbacks"] = fell
        for s in seeds:
            errs = dict(base)
            for arm in ARMS:
                e = R[i].copy()
                e[rows_out] -= corr[arm, s][:, i, :]
                errs[arm] = e
            for ph, pm in phases.items():
                sc = np.broadcast_to(pm[:, None], lt.shape)
                rm, bs, ns = {}, {}, None
                for k, e in errs.items():
                    rm[k], ns, bs[k] = e5.per_station_rmse(e, sc)
                key = f"seed {s} {p} {ph}"
                x = e5.summarize(rm, ns, list(rm), MIN_N)
                okc = ns >= MIN_N
                if okc.any():
                    dshare[key] = float(np.median(
                        (rm["W1"][okc] / rm[0][okc]) ** 2 - (rm["W3"][okc] / rm[0][okc]) ** 2))
                summary[key] = x
                for k in rm:
                    for c in range(len(codes)):
                        rows.append({"seed": s, "param": p, "phase": ph,
                                     "station": codes[c], "model": k, "n": int(ns[c]),
                                     "rmse": float(rm[k][c]) if ns[c] else np.nan,
                                     "bias": float(bs[k][c]) if ns[c] else np.nan})
            for arm in ARMS:
                ci, nu = e8.boot_share(errs[arm], errs[0], rows_out, unit[rows_out], MIN_N)
                boots[f"seed {s} {p} {arm}"] = {"ci": ci, "units": nu}

    for p in g.PARAMS:
        for s in seeds:
            e5.print_block(f"seed {s} {p} all", summary[f"seed {s} {p} all"], units[p])

    if not args.smoke:
        for s in seeds:
            got = round(summary[f"seed {s} foF2 all"]["W1"]["median"], 3)
            want = E009_D_MEDIAN["foF2"][s]
            log(f"check arm W1 seed {s} foF2 median {got:.3f} against E009 arm D "
                f"{want:.3f} -> {'match' if got == want else 'differs, reported'}"
                " (hours and standardization differ by design)")

    for p in g.PARAMS:
        for ph in phases:
            for s in seeds:
                x = summary[f"seed {s} {p} {ph}"]
                if not x["scored"]:
                    print(f"{pre}SHARE {p} {ph} seed {s}: no station scored")
                    continue
                ci = (" [" + ", ".join(
                    f"{a} {boots[f'seed {s} {p} {a}']['ci'][0]:+.3f} to "
                    f"{boots[f'seed {s} {p} {a}']['ci'][1]:+.3f}" for a in ARMS)
                      + f" over {boots[f'seed {s} {p} W1']['units']} storms]"
                      if ph == "all" else "")
                print(f"{pre}SHARE {p} {ph} seed {s}: {x['scored']} stations; rung 0 "
                      f"median {x['0']['median']:.3f} {units[p]}; "
                      + ", ".join(f"{a} {x[a]['median']:.3f} share {x[a]['share_rung0']:+.3f}"
                                  for a in ARMS)
                      + f"; median share_W3 - share_W1 {dshare[f'seed {s} {p} {ph}']:+.3f}; "
                      + ", ".join(f"{a} beats {b} at {x[a]['beats_' + b]}" for a, b in PAIRS)
                      + ci)

    for p in g.PARAMS:
        for ph in phases:
            xs = [summary[f"seed {s} {p} {ph}"] for s in seeds]
            n = xs[0]["scored"]
            if not n:
                continue
            k = e5.k_needed(n)
            w = [x["W3"]["beats_W1"] for x in xs]
            out = ("holds" if sum(v >= k for v in w) >= 2
                   else "refuted" if sum(v <= n / 2 for v in w) >= 2
                   else "inconclusive")
            verdict[f"{p} {ph}"] = {"outcome": out, "W3 beats W1": w, "n": n, "k": k,
                                    "counts": {f"{a} beats {b}": [x[a]["beats_" + b]
                                                                  for x in xs]
                                               for a, b in PAIRS}}
            tag = pre + ("HYPOTHESIS" if (p == "foF2" and ph == "all") else "SECONDARY")
            print(f"{tag} {p} {ph}: W3 beats W1 at {w} of {n} (need {k}) -> {out}; "
                  + "; ".join(f"{a} beats {b} at {[x[a]['beats_' + b] for x in xs]}"
                              for a, b in PAIRS if (a, b) != ("W3", "W1")))

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "share_W3_minus_W1": dshare,
                   "verdict": verdict, "bootstrap": boots,
                   "training": info, "smoke": args.smoke,
                   "scale": dict(zip(g.PARAMS, sd.tolist())), "input_stats": stats},
                  fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
