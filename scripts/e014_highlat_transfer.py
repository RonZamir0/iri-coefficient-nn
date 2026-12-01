"""E014: transfer to high latitudes with high-latitude neighbours.

E010's held-out protocol (D15) run twice in one script: on v1's 49 stations
and folds (V1, which must reproduce E010 station by station), and on
splits/v2.json's 59 stations, which add 10 high-latitude stations to the
folds (D16, V2). A network on all 59 (S2) is trained beside them. The rule
reads Gakona and Tromso, which gain high-latitude neighbours in v2: does
their held-out foF2 share rise? The protocol is frozen in
brain/experiments/E014_highlat_transfer.md; this script implements that and
nothing else. It imports E005's, E007's, E008's, E010's and E012's code.

    PYTHONPATH=src python3 scripts/e014_highlat_transfer.py --out data/e014
    PYTHONPATH=src python3 scripts/e014_highlat_transfer.py --smoke --out <scratch>

--smoke runs one seed for 3 epochs per network, logs no test loss, skips the
check against E010, and reads out on 2017, never the test years.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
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
import e010_station_transfer as e10                      # noqa: E402
import e012_latitude_regime as e12                       # noqa: E402
from training_plots import plot_training                 # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

MIN_N = e10.MIN_N
TARGETS = ("GA762", "TR170")
CONTROL = "JB57N"
NEAREST = {"GA762": ("EI764", 273), "TR170": ("KI167", 197), "JB57N": ("HO54K", 3626)}
MIN_DELTA = 0.10
NAMES = {"GA762": "Gakona", "TR170": "Tromso", "JB57N": "Jang Bogo", "EI764": "Eielson",
         "MM168": "Murmansk", "SO166": "Sodankyla", "THJ77": "Thule", "YA462": "Yakutsk",
         "KI167": "Kiruna", "LO168": "Lovozero", "NO369": "Norilsk",
         "SMJ67": "Sondrestrom", "KS759": "King Salmon"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--labels-extra", default="data/labels_highlat")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--v1", default="splits/v1.json")
    ap.add_argument("--v2", default="splits/v2.json")
    ap.add_argument("--g1", default="splits/g1_v1.json")
    ap.add_argument("--e010", default="data/e010/per_station.csv")
    ap.add_argument("--e012", default="data/e012/per_station.csv")
    ap.add_argument("--out", default="data/e014")
    ap.add_argument("--plots", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plots = args.plots or (args.out if args.smoke else "brain/experiments/training")
    torch.set_num_threads(os.cpu_count() or 1)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    t_start = time.time()
    pre = "SMOKE " if args.smoke else ""

    v1, v2, g1 = sp.load(args.v1), sp.load(args.v2), sp.load(args.g1)
    inv = {s["ursi"]: s for s in json.load(open(args.stations))}
    added = v2["station"]["added"]
    codes = sorted(c for f in v2["station"]["folds"] for c in f)
    lat = np.array([added[c]["lat"] if c in added else inv[c]["lat"] for c in codes])
    lon = np.array([added[c]["lon"] if c in added else inv[c]["lon"] for c in codes])
    v1_codes = sorted(c for f in v1["station"]["folds"] for c in f)
    v1_idx = np.array([codes.index(c) for c in v1_codes])

    # one folder of links, so E005's loader reads both label folders by code
    links = tempfile.mkdtemp(prefix="e014_labels_")
    for d in (args.labels, args.labels_extra):
        for f in glob.glob(os.path.join(d, "*.parquet")):
            os.symlink(os.path.abspath(f), os.path.join(links, os.path.basename(f)))

    ok = True
    worst = 0.0
    for i, c in enumerate(codes):
        for f in glob.glob(os.path.join(links, f"{c}_*.parquet")):
            row = pd.read_parquet(f, columns=["lat", "lon"]).iloc[0]
            worst = max(worst, abs(float(row.lat) - lat[i]), abs(float(row.lon) - lon[i]))
    ok &= worst < 0.01
    log(f"check label-file coordinates against v2: max |difference| {worst:.4f} degrees "
        f"-> {'match' if worst < 0.01 else 'MISMATCH'}")

    log("loading labels, PyIRI and the basis")
    hours, obs, pyiri, fsh = e5.load_all_with_basis(links, codes, lat, lon, args.drivers)
    R = obs - pyiri
    log(f"stations {len(codes)}, hours {hours.size}, load {time.time() - t_start:.0f} s")
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    lab = sp.time_labels(v2, "year", hours).to_numpy()
    lab1 = sp.time_labels(v1, "year", hours).to_numpy()
    ok &= bool((lab == lab1).all())
    log(f"check v2 year labels equal v1's -> {'match' if (lab == lab1).all() else 'MISMATCH'}")

    # E005's checks, on v1's 49 stations
    R1, lt1 = R[:, :, v1_idx], lt[:, v1_idx]
    y15 = hours.year == 2015
    have_2015 = [i for i, c in enumerate(v1_codes)
                 if os.path.exists(os.path.join(args.labels, f"{c}_2015.parquet"))]
    for i, p in enumerate(g.PARAMS):
        r = R1[i][y15][:, have_2015]
        r = r[np.isfinite(r)]
        rmse = float(np.sqrt((r ** 2).mean()))
        match = r.size == e4.E002[p][0] and round(rmse, 3) == e4.E002[p][1]
        ok &= match
        log(f"check 2015 rung 0 {p}: n {r.size}, rmse {rmse:.3f} against E002 "
            f"n {e4.E002[p][0]}, rmse {e4.E002[p][1]} -> {'match' if match else 'MISMATCH'}")
    fit4 = np.broadcast_to((lab == sp.TRAIN)[:, None], lt1.shape)
    test4 = np.broadcast_to((lab == sp.TEST)[:, None], lt1.shape)
    for i, p in enumerate(g.PARAMS):
        g1o, o2, o3, _ = e4.fit_offsets(R1[i], fit4, lt1)
        for k, want in e5.E004_YEAR[p].items():
            r, n, _ = e5.per_station_rmse(R1[i] - e4.offset(k, g1o, o2, o3, lt1), test4)
            med = round(float(np.median(r[n >= MIN_N])), 3)
            ok &= med == want
            log(f"check E004 year rung {k} {p}: median {med:.3f} against {want:.3f} "
                f"-> {'match' if med == want else 'MISMATCH'}")

    # folds and distances, per station set
    def folds_of(spec, cs):
        fo = np.full(len(cs), -1)
        for f, fold in enumerate(spec["station"]["folds"]):
            for c in fold:
                fo[cs.index(c)] = f
        return fo
    fold1, fold2 = folds_of(v1, v1_codes), folds_of(v2, codes)
    contains = all(set(a) <= set(b) for a, b in zip(v1["station"]["folds"],
                                                    v2["station"]["folds"]))
    part = (fold2 >= 0).all() and sum(len(f) for f in v2["station"]["folds"]) == len(codes)
    ok &= bool(contains and part)
    log(f"check v2 folds partition {len(codes)} stations and contain v1's: sizes "
        f"{[len(f) for f in v2['station']['folds']]} -> "
        f"{'match' if contains and part else 'MISMATCH'}")

    def nearest(la, lo, fo):
        d, k = np.zeros(len(fo)), np.zeros(len(fo), int)
        for c in range(len(fo)):
            other = np.flatnonzero(fo != fo[c])
            dist = [great_circle(la[c], lo[c], la[t], lo[t]) for t in other]
            d[c], k[c] = min(dist), other[int(np.argmin(dist))]
        return d, k
    d1, _ = nearest(lat[v1_idx], lon[v1_idx], fold1)
    d2, k2 = nearest(lat, lon, fold2)
    for c, (want_k, want_d) in NEAREST.items():
        i = codes.index(c)
        match = codes[k2[i]] == want_k and abs(d2[i] - want_d) < 1.0
        ok &= match
        log(f"check v2 nearest other-fold station to {c}: {codes[k2[i]]} at {d2[i]:.0f} km "
            f"against {want_k} at {want_d} km -> {'match' if match else 'MISMATCH'}")

    g1_peaks = [pd.Timestamp(s["t_min"]) for s in g1["storms"]]
    g1_win, _ = e8.windows(hours, g1_peaks, *g1["storm_window_hours"])

    # inputs, as E010
    X_raw, groups = e5.driver_features(args.drivers, hours)
    cols_d = e7.arm_columns(groups, e8.ARMS["D"])
    gd = groups[cols_d]
    n_in = int(cols_d.sum())
    ok &= n_in == e8.N_IN["D"]
    log(f"check inputs: {n_in} against {e8.N_IN['D']} -> "
        f"{'match' if n_in == e8.N_IN['D'] else 'MISMATCH'}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")

    m_idx = torch.from_numpy(((hours.year - e5.YEARS[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    to_t = lambda a: torch.from_numpy(                              # noqa: E731
        np.ascontiguousarray(a.transpose(1, 0, 2)).astype(np.float32))
    seeds = e5.SEEDS[:1] if args.smoke else e5.SEEDS
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    info = {}

    def arm(name, idx, fo, seen):
        """E010's training on stations idx with folds fo. Returns the
        corrections on the readout rows, per network and seed, and the rows."""
        Ra, pa = R[:, :, idx], pyiri[:, :, idx]
        valid = np.isfinite(X_raw[:, cols_d]).all(1) & np.isfinite(pa).all((0, 2))
        any_all = np.isfinite(Ra).any((0, 2))
        tr_all = np.flatnonzero(valid & (lab == sp.TRAIN) & any_all)
        Xd, stats = e5.standardize(X_raw[:, cols_d], gd, tr_all)
        X = torch.from_numpy(Xd.astype(np.float32))
        te = np.flatnonzero(valid & (lab == sp.TEST))
        rows_out = np.flatnonzero(valid & (lab == sp.VAL)) if args.smoke else te
        Ft = torch.from_numpy(np.ascontiguousarray(fsh[:, :, idx, :]))
        F_of = lambda r: Ft[m_idx[r], ut[r]]                        # noqa: E731
        log(f"{name}: {len(idx)} stations; standardization rows {tr_all.size}; "
            f"test hours {te.size}")
        corr = {}

        def run(net_name, held, title, png):
            Rk = Ra.copy()
            Rk[:, :, held] = np.nan
            any_k = np.isfinite(Rk).any((0, 2))
            tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_k)
            va = np.flatnonzero(valid & (lab == sp.VAL) & any_k)
            fit = np.zeros((hours.size, len(idx)), bool)
            fit[tr] = True
            fit &= ~held[None, :]
            sd = np.array([np.nanstd(Rk[i][fit]) for i in range(len(g.PARAMS))])
            var = torch.tensor(sd ** 2, dtype=torch.float32)
            Rt = to_t(Rk)
            leak = int(torch.isfinite(Rt[np.concatenate([tr, va])][:, :, torch.from_numpy(held)]).sum())
            log(f"{net_name}: train {tr.size} hours, val {va.size}; D6 scale foF2 "
                f"{sd[0]:.3f}, hmF2 {sd[1]:.3f}; check held-out labels in training {leak} "
                f"-> {'match' if leak == 0 else 'MISMATCH'}")
            if leak:
                sys.exit("held-out labels reach training; stop")
            torch.manual_seed(0)
            if np.abs(e5.correction(e5.Net(X.shape[1], sd), X, F_of, te)).max() > 1e-6:
                sys.exit("untrained network is not rung 0; stop")
            if args.smoke:
                monitor = {"train": tr}
            else:
                Rtest = Ra.copy()
                Rtest[:, :, ~held if held.any() else np.zeros(len(idx), bool)] = np.nan
                monitor = {"train": tr, "test": (te, to_t(Rtest))}
            curves = {}
            for seed in seeds:
                t0 = time.time()
                log(net_name)
                net, best_ep, curve = e5.train(seed, X, F_of, Rt, tr, va, var, sd, epochs,
                                               log, monitor=monitor)
                info[f"{net_name} {seed}"] = {"best_epoch": best_ep,
                                              "best_val": min(c["val"] for c in curve),
                                              "minutes": (time.time() - t0) / 60}
                curves[f"seed {seed}"] = pd.DataFrame(curve)
                curves[f"seed {seed}"].to_csv(
                    os.path.join(args.out, f"curve_{net_name}_seed{seed}.csv"), index=False)
                torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                            "groups": gd.tolist(), "codes": [codes[i] for i in idx],
                            "scale": sd.tolist(),
                            "held_out": [codes[idx[c]] for c in np.flatnonzero(held)]},
                           os.path.join(args.out, f"model_{net_name}_seed{seed}.pt"))
                corr[net_name, seed] = e5.correction(net, X, F_of, rows_out)
            plot_training(curves, title + (" (smoke)" if args.smoke else ""),
                          os.path.join(plots, png))
            log(f"VAL {net_name}: best validation loss by seed "
                + ", ".join(f"{info[f'{net_name} {s}']['best_val']:.4f}" for s in seeds)
                + "; best epoch " + ", ".join(str(info[f"{net_name} {s}"]["best_epoch"])
                                              for s in seeds))

        if seen:
            run(f"{name}_seen", np.zeros(len(idx), bool),
                f"E014, network trained on all {len(idx)} stations, with the added "
                "high-latitude stations\ntrained 8 years, tested on 2014 and 2019",
                f"E014_{name}_seen.png")
        for f in range(int(fo.max()) + 1):
            held = fo == f
            run(f"{name}_fold{f + 1}", held,
                f"E014, network trained without station group {f + 1} of "
                f"{'v2' if len(idx) > 49 else 'v1'} ({int(held.sum())} stations)\n"
                f"trained on the other {int((~held).sum())} stations; test is the "
                "held-out group in 2014 and 2019", f"E014_{name}_fold{f + 1}.png")
        return corr, rows_out

    def errors(name, idx, fo, corr, rows_out, seen):
        """Per param and seed: PyIRI, held-out and (if trained) seen errors."""
        out = {}
        for i, p in enumerate(g.PARAMS):
            for s in seeds:
                base = R[i][:, idx]
                e_lso = base.copy()
                for f in range(int(fo.max()) + 1):
                    h = np.flatnonzero(fo == f)
                    e_lso[np.ix_(rows_out, h)] -= corr[f"{name}_fold{f + 1}", s][:, i, h]
                out[p, s] = {"0": base, "LSO": e_lso}
                if seen:
                    e_s = base.copy()
                    e_s[rows_out] -= corr[f"{name}_seen", s][:, i, :]
                    out[p, s]["S"] = e_s
        return out

    def score(errs, idx, rows_out):
        """RMSE and n per (param, seed, class, model) and station."""
        sc0 = np.zeros((hours.size, len(idx)), bool)
        sc0[rows_out] = True
        res = {}
        for (p, s), e in errs.items():
            for cname, cmask in (("all", np.ones(hours.size, bool)), ("G1", g1_win)):
                sc = sc0 & cmask[:, None]
                for m, err in e.items():
                    rm, n, _ = e5.per_station_rmse(err, sc)
                    res[p, s, cname, m] = (rm, n)
        return res

    # V1 first: it must reproduce E010 before anything else is trusted
    corr1, rows1 = arm("V1", v1_idx, fold1, seen=False)
    res1 = score(errors("V1", v1_idx, fold1, corr1, rows1, False), v1_idx, rows1)
    if not args.smoke:
        ref = pd.read_csv(args.e010)
        ref = ref[(ref.model == "LSO") & (ref["class"] == "all") & (ref.years == "all")]
        diff = 0.0
        for (p, s, cname, m), (rm, n) in res1.items():
            if cname != "all" or m != "LSO":
                continue
            want = ref[(ref.param == p) & (ref.seed == s)].set_index("station").rmse
            got = pd.Series(rm, index=v1_codes)[n > 0]
            diff = max(diff, float((got - want.reindex(got.index)).abs().max()))
        match = diff < 1e-6
        log(f"check V1 against E010 held-out RMSE, every station and seed: max |difference| "
            f"{diff:.2e} -> {'match' if match else 'MISMATCH'}")
        if not match:
            sys.exit("V1 does not reproduce E010; stop")

    all_idx = np.arange(len(codes))
    corr2, rows2 = arm("V2", all_idx, fold2, seen=True)
    res2 = score(errors("V2", all_idx, fold2, corr2, rows2, True), all_idx, rows2)

    # readout
    log("readout on " + ("SMOKE 2017, not a result" if args.smoke else "test years"))
    e012 = pd.read_csv(args.e012)
    band = e012[(e012.param == "foF2") & (e012["class"] == "all")].set_index("station").band
    rows, summary = [], {}
    for p in g.PARAMS:
        for cname in ("all", "G1"):
            for s in seeds:
                for arm_name, res, cs, dd in (("V1", res1, v1_codes, d1), ("V2", res2, codes, d2)):
                    for m in ("0", "LSO", "S"):
                        if (p, s, cname, m) not in res:
                            continue
                        rm, n = res[p, s, cname, m]
                        for c in range(len(cs)):
                            rows.append({"arm": arm_name, "seed": s, "param": p,
                                         "class": cname, "station": cs[c], "model": m,
                                         "n": int(n[c]), "nearest_train_km": float(dd[c]),
                                         "rmse": float(rm[c]) if n[c] else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "per_station.csv"), index=False)

    def shares(arm_name, p, cname, m):
        """Per station and seed share of PyIRI's MSE removed, scored stations only."""
        d = df[(df.arm == arm_name) & (df.param == p) & (df["class"] == cname)
               & (df.n >= MIN_N)]
        t = d.pivot_table(index=["station", "seed"], columns="model", values="rmse")
        return (1 - (t[m] / t["0"]) ** 2).unstack("seed")

    for p in g.PARAMS:
        for cname in ("all", "G1"):
            key = f"{p} {cname}"
            sh1, sh2, shs = (shares("V1", p, cname, "LSO"), shares("V2", p, cname, "LSO"),
                             shares("V2", p, cname, "S"))
            delta = (sh2 - sh1).dropna(how="all")
            res = {"stations": {}}
            for c in TARGETS + (CONTROL,):
                if c not in delta.index:
                    log(f"{pre}{key} {c}: not scored")
                    continue
                dv = delta.loc[c].to_numpy()
                up = int((dv > 0).sum())
                med = float(np.median(dv))
                improves = up >= len(seeds) // 2 + 1 and med >= MIN_DELTA
                res["stations"][c] = {"v1": sh1.loc[c].tolist(), "v2": sh2.loc[c].tolist(),
                                      "delta": dv.tolist(), "median_delta": med,
                                      "improves": bool(improves),
                                      "seen_v2": shs.loc[c].tolist()}
                log(f"{pre}{key} {NAMES[c]}: held-out share v1 "
                    + ", ".join(f"{x:+.3f}" for x in sh1.loc[c])
                    + "; v2 " + ", ".join(f"{x:+.3f}" for x in sh2.loc[c])
                    + f"; delta median {med:+.3f}, up in {up} of {len(seeds)} seeds"
                    + (f" -> {'improves' if improves else 'does not improve'}"
                       if c in TARGETS else " (control)")
                    + "; seen in v2 " + ", ".join(f"{x:+.3f}" for x in shs.loc[c]))
            tg = [res["stations"].get(c) for c in TARGETS]
            if all(x is not None for x in tg):
                if all(x["improves"] for x in tg):
                    out = "holds"
                elif all(x["median_delta"] <= 0 for x in tg):
                    out = "refuted"
                else:
                    out = "partial"
                res["outcome"] = out
                tag = "HYPOTHESIS" if key == "foF2 all" else "SECONDARY"
                log(f"{pre}{tag} {key}: Gakona "
                    f"{'improves' if tg[0]['improves'] else 'does not improve'}, Tromso "
                    f"{'improves' if tg[1]['improves'] else 'does not improve'} -> {out}")

            # E012's mid-latitude interval, refitted for this param and class
            ref = e012[(e012.param == p) & (e012["class"] == cname) & (e012.band == "mid")]
            a, b, interval = e12.line_fit(ref.d.to_numpy() / 1000, ref.g.to_numpy())
            new = [c for c in sorted(added) if c in sh2.index]
            place = {}
            for c in TARGETS + (CONTROL,) + tuple(new):
                if c not in sh2.index:
                    continue
                gm = float(sh2.loc[c].median())
                lo, hi = interval(d2[codes.index(c)] / 1000)
                place[c] = {"d_km": float(d2[codes.index(c)]), "share": gm,
                            "seen": float(shs.loc[c].median()), "lo": float(lo),
                            "hi": float(hi), "place": e12.place(gm, lo, hi)}
            res["e012_interval"] = place
            log(f"{pre}{key} against E012's mid-latitude interval, v2 held-out medians: "
                + "; ".join(f"{NAMES.get(c, c)} {x['d_km']:.0f} km share {x['share']:+.3f} "
                            f"(seen {x['seen']:+.3f}) vs [{x['lo']:+.3f}, {x['hi']:+.3f}] "
                            f"{x['place']}" for c, x in place.items()))

            mid = [c for c in delta.index if band.get(c) == "mid"]
            per_seed = [int((delta.loc[mid, s] > 0).sum()) for s in seeds]
            res["mid"] = {"n": len(mid), "v2_beats_v1": per_seed,
                          "median_delta": float(delta.loc[mid].median(axis=1).median())}
            log(f"{pre}{key} mid-latitude stations: v2 held-out beats v1 at {per_seed} of "
                f"{len(mid)}; median delta {res['mid']['median_delta']:+.3f}")
            summary[key] = res

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "training": info, "smoke": args.smoke,
                   "nearest_v1_km": dict(zip(v1_codes, d1.tolist())),
                   "nearest_v2_km": dict(zip(codes, d2.tolist()))},
                  fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
