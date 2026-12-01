"""E013: which geomagnetic index carries the storm skill.

E009's setup on the G1 storm split of splits/g1_v1.json (D13, D14), with
D12's 61 inputs cut to every subset of the three geomagnetic indices: all
drivers (D), each index dropped (noKp, noDst, noAE), each index alone with
F10.7 and day-of-year (Kp, Dst, AE), and none (NG). 8 arms, seeds 0, 1 and
2, scored on the 58 held-out G1 storms, overall and by storm phase. Every
arm uses E009's hours and standardization, so D and NG repeat E009's arms.
The protocol is in brain/experiments/E013_index_ablation.md; this script
implements that and nothing else. It imports E005's, E007's, E008's, E009's
and E011's functions and constants.

    PYTHONPATH=src python3 scripts/e013_index_ablation.py --tag E013 --out data/e013
    PYTHONPATH=src python3 scripts/e013_index_ablation.py --smoke --out <scratch>

--smoke runs one seed for 3 epochs per arm, logs no test loss, and reads out on
the validation storms, never the test storms. Training curves go to
brain/experiments/training/<tag>_<arm>.png (the --out folder in a smoke run).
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
import e011_storm_window as e11                          # noqa: E402
from training_plots import plot_training                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402

MIN_N = e4.MIN_SCORED["storm"]
BASE = {"f107": 2, "f107_81": 1, "doy": 2}
INDEX = {"Kp": ("kp", 8), "Dst": ("dst", 24), "AE": ("log1p_ae", 24)}


def keep(names) -> dict:
    return {**BASE, **{INDEX[n][0]: INDEX[n][1] for n in names}}


ARMS = {"D": keep(INDEX), "noKp": keep(("Dst", "AE")), "noDst": keep(("Kp", "AE")),
        "noAE": keep(("Kp", "Dst")), "Kp": keep(("Kp",)), "Dst": keep(("Dst",)),
        "AE": keep(("AE",)), "NG": keep(())}
N_IN = {"D": 61, "noKp": 53, "noDst": 37, "noAE": 37, "Kp": 13, "Dst": 29,
        "AE": 29, "NG": 5}
ARM_TITLE = {"D": "network, all drivers",
             "noKp": "network, all drivers but Kp",
             "noDst": "network, all drivers but Dst",
             "noAE": "network, all drivers but AE",
             "Kp": "network, F10.7, day of year and Kp",
             "Dst": "network, F10.7, day of year and Dst",
             "AE": "network, F10.7, day of year and AE",
             "NG": "network, F10.7 and day of year only"}
E009_MEDIAN = {"D": {0: 0.956, 1: 0.945, 2: 0.937}, "NG": {0: 1.056, 1: 1.065, 2: 1.042}}
# No index is favoured (user, 2026-11-30): each gets the same two labels,
# and the pattern on foF2, all test hours, is the result.
HOLD, REFUTE = 0.8, 0.5
MIN_GAIN = 0.05


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--g1", default="splits/g1_v1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="record number for plot names, e.g. E013")
    ap.add_argument("--plots", default=None,
                    help="training-curve folder; brain/experiments/training, or --out in a smoke run")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not args.smoke and not args.tag:
        sys.exit("a full run needs --tag, the record number it takes")
    tag = args.tag or "smoke"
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

    # inputs, hours and standardization, as E009
    X_raw, groups = e5.driver_features(args.drivers, hours)
    cols_d = e7.arm_columns(groups, ARMS["D"])
    gd = groups[cols_d]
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

    X, sub = {}, {}
    for arm, kp_arm in ARMS.items():
        sub[arm] = e7.arm_columns(gd, kp_arm)
        X[arm] = torch.from_numpy(Xd[:, sub[arm]].astype(np.float32))
        n_in = X[arm].shape[1]
        ok_n = n_in == N_IN[arm]
        log(f"check arm {arm} inputs: {n_in} against {N_IN[arm]}, groups "
            f"{sorted(set(gd[sub[arm]].tolist()))} -> {'match' if ok_n else 'MISMATCH'}")
        if not ok_n:
            sys.exit("input count wrong; stop")
        torch.manual_seed(0)
        c0 = e5.correction(e5.Net(n_in, sd), X[arm], F_of, te)
        log(f"check untrained arm {arm}: max |correction| on test hours "
            f"{np.abs(c0).max():.2e}")
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")

    seeds = e5.SEEDS[:1] if args.smoke else e5.SEEDS
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    monitor = {"train": tr} if args.smoke else {"train": tr, "test": te}
    nets, info = {}, {}
    for arm in ARMS:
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
        png = os.path.join(plots, f"{tag}_{arm}.png")
        plot_training(curves, f"{ARM_TITLE[arm]}\n{e9.TITLE}"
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
    for ph, (a, b) in e11.PHASES.items():
        hi = (lag <= b) if ph == "recovery" else (lag < b)
        phases[ph] = in_rows & (lag >= a) & hi
    log("readout hours by phase: " + ", ".join(f"{k} {int(m.sum())}"
                                                 for k, m in phases.items())
        + f"; rows without a containing peak {int((in_rows & ~inu).sum())}")

    units = {"foF2": "MHz", "hmF2": "km"}
    corr = {key: e5.correction(n, X[key[0]], F_of, rows_out) for key, n in nets.items()}
    rows, summary, boots = [], {}, {}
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
                summary[f"seed {s} {p} {ph}"] = e5.summarize(rm, ns, list(rm), MIN_N)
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
        for arm, want_s in E009_MEDIAN.items():
            for s in seeds:
                got = round(summary[f"seed {s} foF2 all"][arm]["median"], 3)
                log(f"check arm {arm} seed {s} foF2 median {got:.3f} against E009 "
                    f"{want_s[s]:.3f} -> {'match' if got == want_s[s] else 'differs, reported'}")

    # shares, gains over NG and the two rules
    ratio, verdict = {}, {}
    most = len(seeds) // 2 + 1                                       # 2 of 3, 1 in a smoke run
    for p in g.PARAMS:
        for ph in phases:
            for s in seeds:
                x = summary[f"seed {s} {p} {ph}"]
                if not x["scored"]:
                    print(f"{pre}SHARE {p} {ph} seed {s}: no station scored")
                    continue
                sh = {a: x[a]["share_rung0"] for a in ARMS}
                gain = sh["D"] - sh["NG"]
                div = gain if gain != 0 else np.nan
                r = {f"R_{n}": (sh[n] - sh["NG"]) / div for n in INDEX}
                r.update({f"L_{n}": (sh["no" + n] - sh["NG"]) / div for n in INDEX})
                ratio[f"seed {s} {p} {ph}"] = {"gain_D": gain, **r}
                ci = ("; intervals " + ", ".join(
                    f"{a} {boots[f'seed {s} {p} {a}']['ci'][0]:+.3f} to "
                    f"{boots[f'seed {s} {p} {a}']['ci'][1]:+.3f}" for a in ARMS)
                      + f" over {boots[f'seed {s} {p} D']['units']} storms"
                      if ph == "all" else "")
                print(f"{pre}SHARE {p} {ph} seed {s}: {x['scored']} stations; rung 0 "
                      f"median {x['0']['median']:.3f} {units[p]}; "
                      + ", ".join(f"{a} {x[a]['median']:.3f} share {sh[a]:+.3f}"
                                  for a in ARMS)
                      + f"; gain D over NG {gain:+.3f}; "
                      + ", ".join(f"{k} {v:.3f}" for k, v in r.items()) + ci)

            xs = [summary[f"seed {s} {p} {ph}"] for s in seeds]
            n = xs[0]["scored"]
            if not n:
                continue
            k = e5.k_needed(n)
            rs = [ratio.get(f"seed {s} {p} {ph}") for s in seeds]
            enough = sum(r is not None and r["gain_D"] >= MIN_GAIN for r in rs) >= most
            v = {"n": n, "k": k, "gain_D": [r["gain_D"] if r else None for r in rs]}
            for name in INDEX:
                R_x = float(np.median([r[f"R_{name}"] for r in rs]))
                L_x = float(np.median([r[f"L_{name}"] for r in rs]))
                alone = ("inconclusive, too little gain over NG" if not enough
                         else "carries it alone" if R_x >= HOLD
                         else "does not carry it alone" if R_x <= REFUTE
                         else "partial")
                d_no = [x["D"]["beats_no" + name] for x in xs]
                needed = ("needed" if sum(c >= k for c in d_no) >= most
                          else "not needed" if sum(c <= n / 2 for c in d_no) >= most
                          else "inconclusive")
                x_ng = [x[name]["beats_NG"] for x in xs]
                d_x = [x["D"]["beats_" + name] for x in xs]
                v[name] = {"R": R_x, "L": L_x, "alone": alone, "needed": needed,
                           "D beats noX": d_no, "X beats NG": x_ng, "D beats X": d_x}
                print(f"{pre}RULE {p} {ph} {name}: R_{name} {R_x:.3f}, L_{name} {L_x:.3f} "
                      f"(medians of seeds) -> {alone}; D beats no{name} at {d_no} of {n} "
                      f"(need {k}) -> {needed}; {name} beats NG at {x_ng}; D beats "
                      f"{name} at {d_x}")
            alone_set = [nm for nm in INDEX if v[nm]["alone"] == "carries it alone"]
            needed_set = [nm for nm in INDEX if v[nm]["needed"] == "needed"]
            if not enough:
                pattern = "inconclusive: the all-drivers network gains too little over NG"
            elif len(alone_set) == 1 and needed_set in ([], alone_set):
                pattern = f"{alone_set[0]} carries the storm skill"
            elif len(alone_set) >= 2 and not needed_set:
                pattern = f"redundant: {', '.join(alone_set)} each carry it alone"
            elif not alone_set:
                pattern = "no single index carries it; the combination does"
            else:
                pattern = "mixed, described in the record"
            v["alone set"], v["needed set"], v["pattern"] = alone_set, needed_set, pattern
            verdict[f"{p} {ph}"] = v
            if p == "foF2" and ph == "all":
                print(f"{pre}RESULT foF2 all: pattern: {pattern}")
            else:
                print(f"{pre}SECONDARY {p} {ph}: pattern: {pattern}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "ratios": ratio, "verdict": verdict,
                   "bootstrap": boots, "training": info, "smoke": args.smoke,
                   "scale": dict(zip(g.PARAMS, sd.tolist())), "input_stats": stats},
                  fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
