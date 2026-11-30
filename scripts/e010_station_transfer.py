"""E010: transfer to held-out stations, the station folds crossed with the year split.

For each of the 5 station folds of splits/v1.json, one network per seed trains
on the other folds' stations in the year split's train years, early-stops on
those same stations in 2017, and is scored on the held-out fold's stations in
2014 and 2019 (D15). A seen network on all 49 stations, E008's year-split arm
D, is trained beside it. The bar is PyIRI (rung 0, D7). Reported: the transfer
radius (gain against distance to the nearest training station), the transfer
gap to the seen network, and the same on G1 storm hours (D14). The protocol is
frozen in brain/experiments/E010_station_transfer.md; this script implements
that and nothing else. It imports E005's, E007's and E008's functions.

    PYTHONPATH=src python3 scripts/e010_station_transfer.py --out data/e010
    PYTHONPATH=src python3 scripts/e010_station_transfer.py --smoke --out <scratch>

--smoke runs one seed for 3 epochs per network, logs no test loss, skips the
check against E008, and reads out on 2017, never the test years. Training
curves go to brain/experiments/training/ (the --out folder in a smoke run).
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
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e004_baselines as e4                              # noqa: E402
import e005_first_network as e5                          # noqa: E402
import e007_driver_window as e7                          # noqa: E402
import e008_activity_classes as e8                       # noqa: E402
from training_plots import plot_training                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

MIN_N = e4.MIN_SCORED["year"]
E008_SEEN = {"val": (1.5211, 1.5200, 1.5267), "epoch": (7, 13, 8)}
BINS = ((0, 500), (500, 1000), (1000, 2000), (2000, np.inf))
BIN_COUNTS = (9, 16, 15, 9)
LSO, SEEN = "LSO", "S"


def k_or_none(n: int):
    """E005's sign-test k, or None when no count reaches significance at n."""
    try:
        return e5.k_needed(n)
    except StopIteration:
        return None


def radius(gain, d) -> dict:
    """Spearman, binned medians and the least-squares crossing of gain against d."""
    rho, pval = spearmanr(d, gain)
    bins = []
    for lo, hi in BINS:
        m = (d >= lo) & (d < hi)
        bins.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                     "median": float(np.median(gain[m])) if m.any() else np.nan,
                     "positive": int((gain[m] > 0).sum())})
    b, a = np.polyfit(d, gain, 1)
    cross = -a / b if b < 0 else np.nan
    seen = bool(b < 0 and d.min() <= cross <= d.max())
    return {"spearman": float(rho), "p": float(pval), "bins": bins, "a": float(a),
            "b_per_1000km": float(b * 1000), "crossing_km": float(cross) if seen else None,
            "fit_at_max_d": float(a + b * d.max()), "max_d": float(d.max())}


def radius_line(tag, r) -> str:
    bins = "; ".join(f"{int(x['lo'])}-{'' if np.isinf(x['hi']) else int(x['hi'])} km: "
                     f"n {x['n']}, median {x['median']:+.3f}, {x['positive']} above 0"
                     for x in r["bins"])
    cross = (f"crosses 0 at {r['crossing_km']:.0f} km" if r["crossing_km"] is not None
             else f"no crossing out to {r['max_d']:.0f} km, fit there {r['fit_at_max_d']:+.3f}")
    return (f"{tag}: Spearman {r['spearman']:+.3f} (p {r['p']:.3f}); {bins}; "
            f"fit slope {r['b_per_1000km']:+.3f} per 1000 km, {cross}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--g1", default="splits/g1_v1.json")
    ap.add_argument("--e004", default="data/e004/per_station.csv")
    ap.add_argument("--out", default="data/e010")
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
    lab = sp.time_labels(spec, "year", hours).to_numpy()

    # E005's sanity checks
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
    fit4 = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    test4 = np.broadcast_to((lab == sp.TEST)[:, None], lt.shape)
    for i, p in enumerate(g.PARAMS):
        g1o, o2, o3, _ = e4.fit_offsets(R[i], fit4, lt)
        for k, want in e5.E004_YEAR[p].items():
            r, n, _ = e5.per_station_rmse(R[i] - e4.offset(k, g1o, o2, o3, lt), test4)
            med = round(float(np.median(r[n >= MIN_N])), 3)
            match = med == want
            ok &= match
            log(f"check E004 year rung {k} {p}: median {med:.3f} against {want:.3f} "
                f"-> {'match' if match else 'MISMATCH'}")
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check F_SH mode 0: max |value - 1| {m0:.2e}")

    # folds, distances and G1 windows
    folds = spec["station"]["folds"]
    fold_of = np.full(len(codes), -1)
    for f, fold in enumerate(folds):
        for c in fold:
            fold_of[codes.index(c)] = f if fold_of[codes.index(c)] < 0 else -9
    match = (fold_of >= 0).all() and sum(len(f) for f in folds) == len(codes)
    ok &= match
    log(f"check folds partition the {len(codes)} stations: sizes "
        f"{[len(f) for f in folds]} -> {'match' if match else 'MISMATCH'}")
    d = np.array([min(great_circle(lat[c], lon[c], lat[t], lon[t])
                      for t in np.flatnonzero(fold_of != fold_of[c]))
                  for c in range(len(codes))])
    e004 = pd.read_csv(args.e004)
    e004 = e004[(e004.split == "station") & (e004.param == "foF2") & (e004.rung == 0)]
    d4 = e004.set_index("station").nearest_train_km.reindex(codes).to_numpy()
    diff = float(np.nanmax(np.abs(d - d4)))
    counts = tuple(int(((d >= lo) & (d < hi)).sum()) for lo, hi in BINS)
    match = diff < 1.0 and counts == BIN_COUNTS
    ok &= match
    log(f"check distances against E004: max |difference| {diff:.3f} km; bins {counts} "
        f"against {BIN_COUNTS} -> {'match' if match else 'MISMATCH'}")
    g1_peaks = [pd.Timestamp(s["t_min"]) for s in g1["storms"]]
    g1_win, _ = e8.windows(hours, g1_peaks, *g1["storm_window_hours"])
    t = lab == sp.TEST
    log(f"G1 windows in the test years: {int((t & g1_win).sum())} hours, "
        f"{sum(1 for x in g1_peaks if t[hours.get_loc(x)])} peaks")

    # inputs and standardization, exactly as E008's year split
    X_raw, groups = e5.driver_features(args.drivers, hours)
    cols_d = e7.arm_columns(groups, e8.ARMS["D"])
    gd = groups[cols_d]
    n_in = int(cols_d.sum())
    log(f"check inputs: {n_in} against {e8.N_IN['D']} -> "
        f"{'match' if n_in == e8.N_IN['D'] else 'MISMATCH'}; groups "
        + ", ".join(f"{k} {int((gd == k).sum())}" for k in pd.unique(gd)))
    ok &= n_in == e8.N_IN["D"]
    if not ok:
        sys.exit("sanity check failed; stop and find out why")
    have_pyiri = np.isfinite(pyiri).all((0, 2))
    valid = np.isfinite(X_raw[:, cols_d]).all(1) & have_pyiri
    any_all = np.isfinite(R).any((0, 2))
    tr_all = np.flatnonzero(valid & (lab == sp.TRAIN) & any_all)
    log(f"standardization rows: {tr_all.size} train hours with a label anywhere, of "
        f"{int((valid & (lab == sp.TRAIN)).sum())} with all inputs")
    Xd, stats = e5.standardize(X_raw[:, cols_d], gd, tr_all)
    X = torch.from_numpy(Xd.astype(np.float32))
    te = np.flatnonzero(valid & (lab == sp.TEST))
    for name, L in (("train", sp.TRAIN), ("val", sp.VAL), ("test", sp.TEST)):
        log(f"year {name}: {int((lab == L).sum())} hours, "
            f"{int(((lab == L) & ~valid).sum())} dropped for missing inputs or PyIRI")
    rows_out = np.flatnonzero(valid & (lab == sp.VAL)) if args.smoke else te

    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - e5.YEARS[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    to_t = lambda a: torch.from_numpy(                              # noqa: E731
        np.ascontiguousarray(a.transpose(1, 0, 2)).astype(np.float32))

    seeds = e5.SEEDS[:1] if args.smoke else e5.SEEDS
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    info, corr, fits = {}, {}, {}

    def run(name, Rk, held, title, png):
        """Train every seed on labels Rk; score held-out stations' test loss."""
        any_k = np.isfinite(Rk).any((0, 2))
        tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_k)
        va = np.flatnonzero(valid & (lab == sp.VAL) & any_k)
        fit = np.zeros(lt.shape, bool)
        fit[tr] = True
        fit &= ~held[None, :]
        sd = np.array([np.nanstd(Rk[i][fit]) for i in range(len(g.PARAMS))])
        var = torch.tensor(sd ** 2, dtype=torch.float32)
        Rt = to_t(Rk)
        leak = int(torch.isfinite(Rt[np.concatenate([tr, va])][:, :, torch.from_numpy(held)]).sum())
        log(f"{name}: train {tr.size} hours, val {va.size}; D6 scale foF2 {sd[0]:.3f}, "
            f"hmF2 {sd[1]:.3f}; check finite train or val labels at held-out stations "
            f"{leak} -> {'match' if leak == 0 else 'MISMATCH'}")
        if leak:
            sys.exit("held-out labels reach training; stop")
        torch.manual_seed(0)
        c0 = e5.correction(e5.Net(X.shape[1], sd), X, F_of, te)
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")
        if args.smoke:
            monitor = {"train": tr}
        else:
            Rtest = R.copy()
            Rtest[:, :, ~held if held.any() else np.zeros(len(codes), bool)] = np.nan
            monitor = {"train": tr, "test": (te, to_t(Rtest))}
        curves = {}
        for seed in seeds:
            t0 = time.time()
            log(f"{name}")
            net, best_ep, curve = e5.train(seed, X, F_of, Rt, tr, va, var, sd, epochs,
                                           log, monitor=monitor)
            info[f"{name} {seed}"] = {"best_epoch": best_ep,
                                      "epochs_run": curve[-1]["epoch"],
                                      "best_val": min(c["val"] for c in curve),
                                      "minutes": (time.time() - t0) / 60}
            curves[f"seed {seed}"] = pd.DataFrame(curve)
            curves[f"seed {seed}"].to_csv(
                os.path.join(args.out, f"curve_{name}_seed{seed}.csv"), index=False)
            torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                        "groups": gd.tolist(), "codes": codes, "scale": sd.tolist(),
                        "held_out": [codes[c] for c in np.flatnonzero(held)]},
                       os.path.join(args.out, f"model_{name}_seed{seed}.pt"))
            corr[name, seed] = e5.correction(net, X, F_of, rows_out)
        plot_training(curves, title + (" (smoke)" if args.smoke else ""),
                      os.path.join(plots, png))
        log(f"VAL {name}: best validation loss by seed "
            + ", ".join(f"{info[f'{name} {s}']['best_val']:.4f}" for s in seeds)
            + "; best epoch " + ", ".join(str(info[f"{name} {s}"]["best_epoch"])
                                          for s in seeds))
        fits[name] = fit

    # the seen network first: it must reproduce E008's year-split arm D
    run("seen", R, np.zeros(len(codes), bool),
        "E010, network trained on all 49 stations, for comparison\n"
        "trained 8 years, tested on 2014 and 2019", "E010_seen.png")
    if not args.smoke:
        got_v = tuple(round(info[f"seen {s}"]["best_val"], 4) for s in seeds)
        got_e = tuple(info[f"seen {s}"]["best_epoch"] for s in seeds)
        match = got_v == E008_SEEN["val"] and got_e == E008_SEEN["epoch"]
        log(f"check seen network against E008 year arm D: val {got_v}, epochs {got_e} "
            f"against {E008_SEEN['val']}, {E008_SEEN['epoch']} -> "
            f"{'match' if match else 'MISMATCH'}")
        if not match:
            sys.exit("seen network does not reproduce E008; stop")

    for f in range(len(folds)):
        held = fold_of == f
        Rf = R.copy()
        Rf[:, :, held] = np.nan
        run(f"fold{f + 1}", Rf, held,
            f"E010, network trained without station group {f + 1} "
            f"({int(held.sum())} stations)\ntrained on the other {int((~held).sum())} "
            f"stations; test is the held-out group in 2014 and 2019", f"E010_fold{f + 1}.png")

    # readout: each station from the network that never saw it
    log("readout on " + ("SMOKE 2017, not a result" if args.smoke else "test years"))
    score = np.zeros(lt.shape, bool)
    score[rows_out] = True
    classes = {"all": np.ones(hours.size, bool), "G1": g1_win}
    years = ({"all": np.ones(hours.size, bool)} if args.smoke else
             {"all": np.ones(hours.size, bool), "2014": hours.year == 2014,
              "2019": hours.year == 2019})
    units = {"foF2": "MHz", "hmF2": "km"}
    rows, summary, st = [], {}, {}
    for i, p in enumerate(g.PARAMS):
        err1 = R[i].copy()
        for f in range(len(folds)):
            held = fold_of == f
            g1o, _, _, _ = e4.fit_offsets(R[i], fits[f"fold{f + 1}"], lt)
            err1[:, held] = R[i][:, held] - g1o
        for s in seeds:
            e_lso = R[i].copy()
            for f in range(len(folds)):
                held = np.flatnonzero(fold_of == f)
                e_lso[np.ix_(rows_out, held)] -= corr[f"fold{f + 1}", s][:, i, held]
            e_seen = R[i].copy()
            e_seen[rows_out] -= corr["seen", s][:, i, :]
            errs = {0: R[i], 1: err1, LSO: e_lso, SEEN: e_seen}
            for cname, cmask in classes.items():
                for yname, ymask in years.items():
                    sc = score & (cmask & ymask)[:, None]
                    rm, bs, ns = {}, {}, None
                    for k, e in errs.items():
                        rm[k], ns, bs[k] = e5.per_station_rmse(e, sc)
                    key = f"seed {s} {p} {cname} {yname}"
                    summary[key] = e5.summarize(rm, ns, list(rm), MIN_N)
                    st[key] = (rm, ns)
                    for k in rm:
                        for c in range(len(codes)):
                            rows.append({"seed": s, "param": p, "class": cname,
                                         "years": yname, "fold": int(fold_of[c]) + 1,
                                         "station": codes[c], "model": k,
                                         "n": int(ns[c]), "nearest_train_km": float(d[c]),
                                         "rmse": float(rm[k][c]) if ns[c] else np.nan,
                                         "bias": float(bs[k][c]) if ns[c] else np.nan})
    for p in g.PARAMS:
        for s in seeds:
            for cname in classes:
                for yname in years:
                    e5.print_block(f"seed {s} {p} {cname} {yname}",
                                   summary[f"seed {s} {p} {cname} {yname}"], units[p])

    verdict, radii = {}, {}
    for p in g.PARAMS:
        for cname in classes:
            # transfer radius and gap, on per-station shares, median of seeds
            rm0, ns = st[f"seed {seeds[0]} {p} {cname} all"]
            okc = ns >= MIN_N
            share = {m: np.median([1 - (st[f"seed {s} {p} {cname} all"][0][m][okc]
                                        / rm0[0][okc]) ** 2 for s in seeds], axis=0)
                     for m in (LSO, SEEN)}
            r_lso = radius(share[LSO], d[okc])
            r_gap = radius(share[SEEN] - share[LSO], d[okc])
            rt = [summary[f"seed {s} {p} {cname} all"][LSO]["share_rung0"]
                  / summary[f"seed {s} {p} {cname} all"][SEEN]["share_rung0"] for s in seeds]
            radii[f"{p} {cname}"] = {"lso": r_lso, "gap": r_gap, "R_T": rt,
                                     "seen_beats_lso": [summary[f"seed {s} {p} {cname} all"]
                                                        [SEEN]["beats_LSO"] for s in seeds]}
            print(pre + radius_line(f"RADIUS {p} {cname} held-out share", r_lso))
            print(pre + radius_line(f"GAP {p} {cname} seen minus held-out share", r_gap)
                  + f"; R_T by seed {', '.join(f'{x:.3f}' for x in rt)}, median "
                  f"{np.median(rt):.3f}; seen beats held-out at "
                  f"{radii[f'{p} {cname}']['seen_beats_lso']} of {int(okc.sum())}")

            # the rule, and the same counts reported for G1 hours and per fold
            passes, refutes = 0, 0
            for s in seeds:
                x = summary[f"seed {s} {p} {cname} all"]
                n, net, k = x["scored"], x[LSO], k_or_none(x["scored"])
                passed = (k is not None and net["median"] < x["0"]["median"]
                          and net["beats_0"] >= k)
                passes += passed
                refutes += net["beats_0"] <= n / 2
                rm, ns = st[f"seed {s} {p} {cname} all"]
                okc = ns >= MIN_N
                per_fold = []
                for f in range(len(folds)):
                    m = okc & (fold_of == f)
                    per_fold.append(f"group {f + 1} {int((rm[LSO][m] < rm[0][m]).sum())}"
                                    f"/{int(m.sum())} (k {k_or_none(int(m.sum()))})")
                print(f"{pre}RULE {p} {cname} seed {s}: held-out median {net['median']:.3f} "
                      f"vs PyIRI {x['0']['median']:.3f}, beats PyIRI at {net['beats_0']} of "
                      f"{n} (need {k}) -> {'pass' if passed else 'no pass'}; beats rung 1 "
                      f"at {net['beats_1']}; share {net['share_rung0']:+.3f}, seen share "
                      f"{x[SEEN]['share_rung0']:+.3f}; per group {', '.join(per_fold)}")
            out = "holds" if passes >= 2 else "refuted" if refutes >= 2 else "inconclusive"
            verdict[f"{p} {cname}"] = {"outcome": out, "passes": passes}
            tag = pre + ("HYPOTHESIS" if (p == "foF2" and cname == "all") else "SECONDARY")
            print(f"{tag} {p} {cname}: {passes} of {len(seeds)} seeds pass -> {out}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "radius": radii,
                   "training": info, "smoke": args.smoke,
                   "nearest_train_km": dict(zip(codes, d.tolist()))},
                  fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
