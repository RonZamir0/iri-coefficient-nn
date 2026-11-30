"""E008: driver skill in quiet time, G1 storms and Dst storms.

Two arms, D (D12's 61 inputs) and NG (no Kp, Dst or AE, 5 inputs), each with
seeds 0, 1 and 2, trained on the year split and on the storm split of
splits/v1.json. Test hours are read out by activity class: G1 windows (Kp of 5
or more, 24 h before the peak to 72 h after), v1's Dst storm windows, and quiet
hours (outside every G1 window, Kp below 5). The protocol is frozen in
brain/experiments/E008_activity_classes.md; this script implements that and
nothing else. It imports E005's and E007's functions rather than copying them.

    PYTHONPATH=src python3 scripts/e008_activity_classes.py --out data/e008
    PYTHONPATH=src python3 scripts/e008_activity_classes.py --smoke --out <scratch>

--smoke runs one seed for 3 epochs per arm and split, logs no test loss, and
reads out on the validation hours, never the test hours.
Training curves go to brain/experiments/training/ (the --out folder in a smoke
run), drawn by scripts/training_plots.py.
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
from training_plots import plot_training                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402

G1_KP = 5.0
QUIET_KP = 5.0
SPLITS = ("year", "storm")
ARMS = {"D": e7.window(1), "NG": {"f107": 2, "f107_81": 1, "doy": 2}}
N_IN = {"D": 61, "NG": 5}
ARM_TITLE = {"D": "all drivers (F10.7, Kp, Dst, AE, day of year)",
             "NG": "no geomagnetic drivers (F10.7 and day of year only)"}
SPLIT_TITLE = {"year": "trained 8 years, tested on 2014 and 2019",
               "storm": "trained outside 13 storms, tested on 8 Dst storms"}
MIN_N = {"year": e4.MIN_SCORED["year"], "storm": e4.MIN_SCORED["storm"]}
E004_STORM = {"foF2": {0: 1.499, 2: 1.480}, "hmF2": {0: 40.195, 2: 39.824}}
# counts from the drivers at drafting: (hours, G1 window, G1 peaks, Dst window, outside G1)
CLASS_COUNTS = {"year": (17520, 1999, 21, 97, 15521), "storm": (776, 752, 8, 776, 24)}
N_G1_EVENTS = 175
N_BOOT = 1000


def kp_events(kp: pd.Series, thr: float, merge_hours: int = 72) -> list:
    """Peaks of runs with Kp >= thr, the first hour of each run's highest block;
    peaks within merge_hours merge into the higher, as splits.find_storms does."""
    above = kp >= thr - 1e-6
    runs = (above != above.shift()).cumsum()
    found = [(s.idxmax(), float(s.max())) for _, s in kp[above].groupby(runs[above])]
    merged: list[tuple] = []
    for t, m in found:
        if merged and t - merged[-1][0] <= pd.Timedelta(hours=merge_hours):
            if m > merged[-1][1]:
                merged[-1] = (t, m)
        else:
            merged.append((t, m))
    return [t for t, _ in merged]


def windows(hours: pd.DatetimeIndex, peaks, before: int, after: int):
    """Union mask of peak windows, and each hour's nearest containing peak (-1 if none)."""
    unit = np.full(hours.size, -1)
    dist = np.full(hours.size, np.inf)
    for j, t in enumerate(peaks):
        lag = ((hours - t) / pd.Timedelta(hours=1)).to_numpy()
        inside = (lag >= before) & (lag <= after) & (np.abs(lag) < dist)
        unit[inside] = j
        dist[inside] = np.abs(lag[inside])
    return unit >= 0, unit


def unit_sse(err, rows, unit_of_row, n_units):
    """SSE and count per (unit, station) over the given rows."""
    e = err[rows]
    m = np.isfinite(e)
    sse = np.zeros((n_units, e.shape[1]))
    n = np.zeros((n_units, e.shape[1]))
    np.add.at(sse, unit_of_row, np.where(m, e ** 2, 0.0))
    np.add.at(n, unit_of_row, m)
    return sse, n


def boot_share(err_m, err_0, rows, unit_of_row, min_n, seed=0):
    """95% interval of the median-over-stations share of rung 0's MSE removed,
    resampling units (events or months) with replacement."""
    ids, inv = np.unique(unit_of_row, return_inverse=True)
    sm, n = unit_sse(err_m, rows, inv, ids.size)
    s0, _ = unit_sse(err_0, rows, inv, ids.size)
    rng = np.random.default_rng(seed)
    W = np.zeros((N_BOOT, ids.size))
    picks = rng.integers(0, ids.size, (N_BOOT, ids.size))
    np.add.at(W, (np.repeat(np.arange(N_BOOT), ids.size), picks.ravel()), 1)
    Sm, S0, N = W @ sm, W @ s0, W @ n
    share = np.where(N >= min_n, 1 - Sm / np.where(S0 > 0, S0, np.nan), np.nan)
    med = np.nanmedian(share, axis=1)
    return [float(x) for x in np.nanpercentile(med, [2.5, 97.5])], int(ids.size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--out", default="data/e008")
    ap.add_argument("--plots", default=None,
                    help="training-curve folder; brain/experiments/training, or --out in a smoke run")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plots = args.plots or (args.out if args.smoke else "brain/experiments/training")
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
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    labs = {a: sp.time_labels(spec, a, hours).to_numpy() for a in SPLITS}

    # E005's sanity checks, and E004's storm medians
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
    for axis, want_all, min_n in (("year", e5.E004_YEAR, MIN_N["year"]),
                                  ("storm", E004_STORM, MIN_N["storm"])):
        fit4 = np.broadcast_to((labs[axis] == sp.TRAIN)[:, None], lt.shape)
        test4 = np.broadcast_to((labs[axis] == sp.TEST)[:, None], lt.shape)
        for i, p in enumerate(g.PARAMS):
            g1, o2, o3, _ = e4.fit_offsets(R[i], fit4, lt)
            for k, want in want_all[p].items():
                r, n, _ = e5.per_station_rmse(R[i] - e4.offset(k, g1, o2, o3, lt), test4)
                med = round(float(np.median(r[n >= min_n])), 3)
                match = med == want
                ok &= match
                log(f"check E004 {axis} rung {k} {p}: median {med:.3f} against "
                    f"{want:.3f} -> {'match' if match else 'MISMATCH'}")
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check F_SH mode 0: max |value - 1| {m0:.2e}")

    # activity classes, from the hour's own Kp and Dst
    drv = pd.read_parquet(args.drivers).set_index("datetime")
    kp = drv.kp.reindex(hours)
    before, after = spec["storm_window_hours"]
    g1_peaks = kp_events(kp, G1_KP)
    dst_peaks = [pd.Timestamp(s["t_min"]) for s in spec["storms"]]
    g1_win, g1_unit = windows(hours, g1_peaks, before, after)
    dst_win, dst_unit = windows(hours, dst_peaks, before, after)
    quiet = ~g1_win & (kp.to_numpy() < QUIET_KP)
    month_unit = ((hours.year - e5.YEARS[0]) * 12 + hours.month - 1).to_numpy()
    match = len(g1_peaks) == N_G1_EVENTS
    ok &= match
    log(f"check G1 events 2010 to 2020: {len(g1_peaks)} against {N_G1_EVENTS} -> "
        f"{'match' if match else 'MISMATCH'}; Dst windows inside G1 windows "
        f"{int((dst_win & g1_win).sum())} of {int(dst_win.sum())} hours; hours with "
        f"Kp >= 5 in no class {int((~g1_win & ~quiet).sum())}")
    for axis in SPLITS:
        t = labs[axis] == sp.TEST
        got = (int(t.sum()), int((t & g1_win).sum()),
               sum(1 for x in g1_peaks if t[hours.get_loc(x)]),
               int((t & dst_win).sum()), int((t & ~g1_win).sum()))
        match = got == CLASS_COUNTS[axis]
        ok &= match
        log(f"check {axis} test classes (hours, G1, G1 peaks, Dst, outside G1): {got} "
            f"against {CLASS_COUNTS[axis]} -> {'match' if match else 'MISMATCH'}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")

    # inputs: D12's 61 columns, NG a subset of them; hours with all 61
    X_raw, groups = e5.driver_features(args.drivers, hours)
    cols_d = e7.arm_columns(groups, ARMS["D"])
    gd = groups[cols_d]
    sub = {"D": np.ones(gd.size, bool), "NG": e7.arm_columns(gd, ARMS["NG"])}
    for arm in ARMS:
        n_in = int(sub[arm].sum())
        ok_n = n_in == N_IN[arm]
        log(f"check arm {arm} inputs: {n_in} against {N_IN[arm]} -> "
            f"{'match' if ok_n else 'MISMATCH'}; groups "
            + ", ".join(f"{k} {int((gd[sub[arm]] == k).sum())}"
                        for k in pd.unique(gd[sub[arm]])))
        if not ok_n:
            sys.exit("input count wrong; stop")
    have_pyiri = np.isfinite(pyiri).all((0, 2))
    valid = np.isfinite(X_raw[:, cols_d]).all(1) & have_pyiri
    any_label = np.isfinite(R).any((0, 2))

    Rt = torch.from_numpy(np.ascontiguousarray(R.transpose(1, 0, 2)).astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(month_unit.astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731

    seeds = e5.SEEDS[:1] if args.smoke else e5.SEEDS
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    units = {"foF2": "MHz", "hmF2": "km"}
    rows, summary, info, verdict, boots, st = [], {}, {}, {}, {}, {}
    pre = "SMOKE " if args.smoke else ""
    class_units = {"G1": g1_unit, "Dst": dst_unit, "quiet": month_unit}

    for axis in SPLITS:
        lab = labs[axis]
        tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_label)
        va = np.flatnonzero(valid & (lab == sp.VAL) & any_label)
        te = np.flatnonzero(valid & (lab == sp.TEST))
        for name, L in (("train", sp.TRAIN), ("val", sp.VAL), ("test", sp.TEST)):
            log(f"{axis} {name}: {int((lab == L).sum())} hours, "
                f"{int(((lab == L) & ~valid).sum())} dropped for missing inputs or PyIRI")
        Xd, stats = e5.standardize(X_raw[:, cols_d], gd, tr)
        X = {arm: torch.from_numpy(Xd[:, sub[arm]].astype(np.float32)) for arm in ARMS}
        fit = np.zeros(lt.shape, bool)
        fit[tr] = True
        sd = np.array([np.nanstd(R[i][fit]) for i in range(len(g.PARAMS))])
        var = torch.tensor(sd ** 2, dtype=torch.float32)
        log(f"{axis} D6 scale, PyIRI residual SD over train cells: "
            + ", ".join(f"{p} {s:.3f}" for p, s in zip(g.PARAMS, sd)))
        for arm in ARMS:
            torch.manual_seed(0)
            c0 = e5.correction(e5.Net(X[arm].shape[1], sd), X[arm], F_of, te)
            log(f"check untrained {axis} arm {arm}: max |correction| on test hours "
                f"{np.abs(c0).max():.2e}")
            if np.abs(c0).max() > 1e-6:
                sys.exit("untrained network is not rung 0; stop")

        monitor = {"train": tr} if args.smoke else {"train": tr, "test": te}
        nets = {}
        for arm in ARMS:
            curves = {}
            for seed in seeds:
                t0 = time.time()
                log(f"{axis} arm {arm}")
                net, best_ep, curve = e5.train(seed, X[arm], F_of, Rt, tr, va, var, sd,
                                               epochs, log, monitor=monitor)
                nets[arm, seed] = net
                info[f"{axis} {arm} {seed}"] = {
                    "best_epoch": best_ep, "epochs_run": curve[-1]["epoch"],
                    "best_val": min(c["val"] for c in curve),
                    "minutes": (time.time() - t0) / 60}
                curves[f"seed {seed}"] = pd.DataFrame(curve)
                curves[f"seed {seed}"].to_csv(os.path.join(
                    args.out, f"curve_{axis}_{arm}_seed{seed}.csv"), index=False)
                torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                            "groups": gd[sub[arm]].tolist(), "codes": codes,
                            "scale": sd.tolist()},
                           os.path.join(args.out, f"model_{axis}_{arm}_seed{seed}.pt"))
            png = os.path.join(plots, f"E008_{axis}_{arm}.png")
            plot_training(curves, f"E008, {ARM_TITLE[arm]}\n{SPLIT_TITLE[axis]}"
                          + (" (smoke)" if args.smoke else ""), png)
            log(f"wrote {png}")
            log(f"VAL {axis} arm {arm}: best validation loss by seed "
                + ", ".join(f"{info[f'{axis} {arm} {s}']['best_val']:.4f}" for s in seeds)
                + "; best epoch " + ", ".join(
                    str(info[f"{axis} {arm} {s}"]["best_epoch"]) for s in seeds))

        # readout by class: test hours, or validation hours in a smoke run
        rows_out = va if args.smoke else te
        log(f"{axis} readout on "
            + ("SMOKE validation hours, not a result" if args.smoke else "test hours"))
        score = np.zeros(lt.shape, bool)
        score[rows_out] = True
        classes = ({"G1": g1_win, "quiet": quiet, "Dst": dst_win} if axis == "year"
                   else {"Dst": dst_win})
        years = ({"all": np.ones(hours.size, bool)} if args.smoke or axis == "storm"
                 else {"all": np.ones(hours.size, bool), "2014": hours.year == 2014,
                       "2019": hours.year == 2019})
        corr = {key: e5.correction(n, X[key[0]], F_of, rows_out) for key, n in nets.items()}
        for i, p in enumerate(g.PARAMS):
            g1, o2, o3, fell = e4.fit_offsets(R[i], fit, lt)
            base = {k: R[i] - e4.offset(k, g1, o2, o3, lt) for k in e5.RUNGS}
            summary[f"{axis} {p} rung fallbacks"] = fell
            for s in seeds:
                errs = dict(base)
                for arm in ARMS:
                    e = R[i].copy()
                    e[rows_out] -= corr[arm, s][:, i, :]
                    errs[arm] = e
                for cname, cmask in classes.items():
                    for yname, ymask in years.items():
                        sc = score & (cmask & ymask)[:, None]
                        rm, bs, ns = {}, {}, None
                        for k, e in errs.items():
                            rm[k], ns, bs[k] = e5.per_station_rmse(e, sc)
                        key = f"{axis} seed {s} {p} {cname} {yname}"
                        summary[key] = e5.summarize(rm, ns, list(rm), MIN_N[axis])
                        st[key] = (rm, ns)
                        for k in rm:
                            for c in range(len(codes)):
                                rows.append({"split": axis, "seed": s, "param": p,
                                             "class": cname, "years": yname,
                                             "station": codes[c], "model": k,
                                             "n": int(ns[c]),
                                             "rmse": float(rm[k][c]) if ns[c] else np.nan,
                                             "bias": float(bs[k][c]) if ns[c] else np.nan})
                    # intervals over events or months; the year split's single Dst
                    # storm has none
                    if axis == "year" and cname == "Dst":
                        continue
                    r_c = rows_out[cmask[rows_out]]
                    for arm in ARMS:
                        ci, nu = boot_share(errs[arm], errs[0], r_c,
                                            class_units[cname][r_c], MIN_N[axis])
                        boots[f"{axis} seed {s} {p} {cname} {arm}"] = {"ci": ci,
                                                                       "units": nu}

        for p in g.PARAMS:
            for s in seeds:
                for cname in classes:
                    for yname in years:
                        e5.print_block(f"{axis} seed {s} {p} {cname} {yname}",
                                       summary[f"{axis} seed {s} {p} {cname} {yname}"],
                                       units[p])

    # class summaries, every split, class, seed and parameter
    for axis in SPLITS:
        cls = ("G1", "quiet", "Dst") if axis == "year" else ("Dst",)
        for p in g.PARAMS:
            for cname in cls:
                for s in seeds:
                    rm, ns = st[f"{axis} seed {s} {p} {cname} all"]
                    okc = ns >= MIN_N[axis]
                    sh = {a: 1 - (rm[a][okc] / rm[0][okc]) ** 2 for a in ARMS}
                    red = {a: float(np.median(rm[0][okc] - rm[a][okc])) if okc.any()
                           else np.nan for a in ARMS}
                    b = {a: boots.get(f"{axis} seed {s} {p} {cname} {a}") for a in ARMS}
                    x = summary[f"{axis} seed {s} {p} {cname} all"]
                    ci = lambda a: (f" [{b[a]['ci'][0]:+.3f}, {b[a]['ci'][1]:+.3f}] over "  # noqa: E731
                                    f"{b[a]['units']} units" if b[a] else "")
                    print(f"{pre}CLASS {axis} {p} {cname} seed {s}: {int(okc.sum())} stations; "
                          f"rung 0 median {x['0']['median']:.3f} {units[p]}; "
                          + "; ".join(f"{a} share {np.median(sh[a]) if okc.any() else np.nan:+.3f}"
                                      f"{ci(a)}, reduction {red[a]:.3f} {units[p]}"
                                      for a in ARMS)
                          + f"; D beats NG at {x['D']['beats_NG']}, median share_D - share_NG "
                          f"{np.median(sh['D'] - sh['NG']) if okc.any() else np.nan:+.3f}; "
                          f"D beats rung 0, 1, 2, 3 at {x['D']['beats_0']}, {x['D']['beats_1']}, "
                          f"{x['D']['beats_2']}, {x['D']['beats_3']}")

    # H1: share in G1 windows against quiet hours, same station, year split
    for p in g.PARAMS:
        for arm in ARMS:
            counts, n = [], 0
            for s in seeds:
                rg, ng = st[f"year seed {s} {p} G1 all"]
                rq, nq = st[f"year seed {s} {p} quiet all"]
                both = (ng >= MIN_N["year"]) & (nq >= MIN_N["year"])
                shg = 1 - (rg[arm][both] / rg[0][both]) ** 2
                shq = 1 - (rq[arm][both] / rq[0][both]) ** 2
                counts.append(int((shg > shq).sum()))
                n = int(both.sum())
            k = e5.k_needed(n)
            out = ("larger in storms" if sum(c >= k for c in counts) >= 2
                   else "larger in quiet" if sum(c <= n - k for c in counts) >= 2
                   else "no significant difference")
            verdict[f"H1 {p} {arm}"] = {"outcome": out, "counts": counts, "n": n, "k": k}
            tag = pre + ("HYPOTHESIS H1" if (p == "foF2" and arm == "D") else "SECONDARY H1")
            print(f"{tag} {p} arm {arm}: share in G1 windows exceeds share in quiet "
                  f"hours at {counts} of {n} stations (need {k}, or {n - k} or fewer "
                  f"for quiet) -> {out}")

    # H2: D against rung 0 during the 8 test Dst storms, storm split
    for p in g.PARAMS:
        passes, refutes, r2 = 0, 0, 0
        for s in seeds:
            x = summary[f"storm seed {s} {p} Dst all"]
            n, d, k = x["scored"], x["D"], e5.k_needed(x["scored"])
            passed = d["median"] < x["0"]["median"] and d["beats_0"] >= k
            passes += passed
            refutes += d["beats_0"] <= n / 2
            r2 += d["median"] < x["2"]["median"] and d["beats_2"] >= k
            print(f"{pre}RULE H2 {p} seed {s}: D median {d['median']:.3f} vs rung 0 "
                  f"{x['0']['median']:.3f}, beats rung 0 at {d['beats_0']} of {n} "
                  f"(need {k}) -> {'pass' if passed else 'no pass'}; vs rung 2 median "
                  f"{x['2']['median']:.3f}, beats it at {d['beats_2']}; beats rung 1 at "
                  f"{d['beats_1']}, rung 3 at {d['beats_3']}")
        out = "holds" if passes >= 2 else "refuted" if refutes >= 2 else "inconclusive"
        verdict[f"H2 {p}"] = {"outcome": out, "passes": passes,
                              "E005 rule vs rung 2 passes": r2}
        tag = pre + ("HYPOTHESIS H2" if p == "foF2" else "SECONDARY H2")
        print(f"{tag} {p}: {passes} of {len(seeds)} seeds pass -> {out}; E005's rule "
              f"against rung 2 passes in {r2} of {len(seeds)}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "bootstrap": boots,
                   "training": info, "smoke": args.smoke,
                   "g1_peaks": [str(t) for t in g1_peaks]}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
