"""E018, the release model: D20's recipe retrained through 2024, scored on fresh years.

Trains v2 (seen model, 5 seeds, and one network per fold, 3 seeds) on
splits/v5.json, then scores it and E016's v1 once on 2025 and 2026, which
no record had read. Its rule picks the release weights (D21). The protocol
is fixed in brain/experiments/E018_release_model.md.

    PYTHONPATH=src python3 scripts/e018_release_model.py --out data/e018
    PYTHONPATH=src python3 scripts/e018_release_model.py --smoke --out <scratch>

A smoke run trains one seed for 3 epochs, the seen model and fold 1, and
scores the validation years in place of the test years; it never loads
test labels and its readout is not a result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e004_baselines as e4                              # noqa: E402
import e005_first_network as e5                          # noqa: E402
import e008_activity_classes as e8                       # noqa: E402
import e012_latitude_regime as e12                       # noqa: E402
import e016_final_model as e16                           # noqa: E402
import e017_scorecard as e17                             # noqa: E402
import final_data as fd                                  # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402
from training_plots import plot_training                 # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

SPLITS, DRIVERS, V1 = "splits/v5.json", "data/drivers_v5.parquet", "data/e016"
HIGH_FLUX = 157.0                  # E016's training maximum of the trailing 81-day F10.7
PINS0 = {"foF2": 1.125, "hmF2": 32.518}          # E015, rung 0 on validation
E016_VAL = {"foF2": 0.866, "hmF2": 28.391}       # E016, seen ensemble on validation
MIN_N, MIN_N_STORM = e17.MIN_N, e17.MIN_N_STORM
KEYS = ("0", "2", "v1", "v2", "v1_new", "v2_new")
UNITS = e17.UNITS


def apply_stats(X_raw, groups, stats):
    """Standardize with saved per-group statistics (day of year is left as is)."""
    X = X_raw.copy()
    for k, (mu, sd) in stats.items():
        cols = groups == k
        X[:, cols] = (X[:, cols] - mu) / sd
    return X


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/e018")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plots", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plots = args.plots or (args.out if args.smoke else "brain/experiments/training")
    torch.set_num_threads(os.cpu_count() or 1)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    t_start = time.time()

    hours, obs, pyiri, fsh, codes, lat, lon, spec = fd.load(SPLITS, drivers=DRIVERS,
                                                            lock_test=True, log=log)
    v1_codes = torch.load(os.path.join(V1, "model_seen_seed0.pt"), weights_only=False)["codes"]
    assert codes == v1_codes, "v5's stations differ from E016's"
    locked = hours.year.isin(spec["year"][sp.TEST])
    n_leak = int(np.isfinite(obs[:, locked]).sum())
    log(f"check test labels finite during training: {n_leak} -> "
        f"{'match' if n_leak == 0 else 'MISMATCH'}")
    R = (obs - pyiri).astype(np.float64)
    del obs
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    fit_all = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    val_all = np.broadcast_to((lab == sp.VAL)[:, None], lt.shape)
    ok = n_leak == 0
    for i, p in enumerate(g.PARAMS):
        r, n, _ = e5.per_station_rmse(R[i], val_all)
        med = round(float(np.median(r[n >= MIN_N])), 3)
        ok &= med == PINS0[p]
        log(f"check E015 pin rung 0 {p}: {med:.3f} against {PINS0[p]:.3f} -> "
            f"{'match' if med == PINS0[p] else 'MISMATCH'}")

    X_raw, groups = fd.inputs(hours, DRIVERS)
    valid = np.isfinite(X_raw).all(1) & np.isfinite(pyiri).all((0, 2))
    any_label = np.isfinite(R).any((0, 2))
    tr0, va0 = valid & (lab == sp.TRAIN), valid & (lab == sp.VAL)
    fsh = np.array(fsh)
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - hours.year[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    to_t = lambda a: torch.from_numpy(                              # noqa: E731
        np.ascontiguousarray(a.transpose(1, 0, 2)).astype(np.float32))
    ens = lambda nets, Xt, rows: np.mean(                            # noqa: E731
        [e5.correction(n, Xt, F_of, rows) for n in nets], 0)

    # v1, exactly as E016 saved it, must reproduce its validation medians here
    v1_seen, stats1 = e17.load_nets(V1, "seen", e16.SEEN_SEEDS, X_raw.shape[1])
    X1t = torch.from_numpy(apply_stats(X_raw, groups, stats1).astype(np.float32))
    rows_val = np.flatnonzero(va0)
    c = ens(v1_seen, X1t, rows_val)
    for i, p in enumerate(g.PARAMS):
        r, n, _ = e5.per_station_rmse(R[i][rows_val] - c[:, i, :],
                                      np.ones((rows_val.size, len(codes)), bool))
        med = round(float(np.median(r[n >= MIN_N])), 3)
        ok &= med == E016_VAL[p]
        log(f"check E016 seen ensemble validation {p}: {med:.3f} against "
            f"{E016_VAL[p]:.3f} -> {'match' if med == E016_VAL[p] else 'MISMATCH'}")
    if not ok:
        sys.exit("check failed; stop and find out why")

    # train v2
    X2, stats2 = e5.standardize(X_raw, groups, np.flatnonzero(tr0 & any_label))
    X2t = torch.from_numpy(X2.astype(np.float32))
    log(f"v2: stations {len(codes)}, train hours {int((tr0 & any_label).sum())}, "
        f"validation hours {rows_val.size}")
    fold_of = np.full(len(codes), -1)
    for f, fold in enumerate(spec["station"]["folds"]):
        for cd in fold:
            fold_of[codes.index(cd)] = f
    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    info, v2_nets = {}, {}

    def run(name, Rk, held, seeds, title, png):
        any_k = np.isfinite(Rk).any((0, 2))
        tr, va = np.flatnonzero(tr0 & any_k), np.flatnonzero(va0 & any_k)
        sd = np.array([np.nanstd(Rk[i][tr]) for i in range(len(g.PARAMS))])
        var = torch.tensor(sd ** 2, dtype=torch.float32)
        Rt = to_t(Rk)
        leak = int(torch.isfinite(Rt[np.concatenate([tr, va])][:, :, torch.from_numpy(held)]).sum())
        log(f"{name}: train {tr.size} hours, val {va.size}; D6 scale foF2 {sd[0]:.3f}, "
            f"hmF2 {sd[1]:.3f}; check finite train or val labels at held-out stations "
            f"{leak} -> {'match' if leak == 0 else 'MISMATCH'}")
        if leak:
            sys.exit("held-out labels reach training; stop")
        torch.manual_seed(0)
        c0 = e5.correction(e5.Net(X2.shape[1], sd), X2t, F_of, rows_val)
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")
        curves, nets = {}, []
        for seed in seeds:
            t0 = time.time()
            net, best_ep, curve = e5.train(seed, X2t, F_of, Rt, tr, va, var, sd, epochs,
                                           log, monitor={"train": tr})
            info[f"{name} {seed}"] = {"best_epoch": best_ep, "epochs_run": curve[-1]["epoch"],
                                      "best_val": min(x["val"] for x in curve),
                                      "minutes": (time.time() - t0) / 60}
            curves[f"seed {seed}"] = pd.DataFrame(curve)
            curves[f"seed {seed}"].to_csv(
                os.path.join(args.out, f"curve_{name}_seed{seed}.csv"), index=False)
            torch.save({"state_dict": net.state_dict(), "input_stats": stats2,
                        "groups": groups.tolist(), "codes": codes, "scale": sd.tolist(),
                        "held_out": [codes[k] for k in np.flatnonzero(held)],
                        "splits": SPLITS, "drivers": DRIVERS, "window_days": fd.WINDOW_DAYS},
                       os.path.join(args.out, f"model_{name}_seed{seed}.pt"))
            nets.append(net)
        v2_nets[name] = nets
        plot_training(curves, title + (" (smoke)" if args.smoke else ""),
                      os.path.join(plots, png))
        log(f"VAL {name}: best validation loss by seed "
            + ", ".join(f"{info[f'{name} {s}']['best_val']:.4f}" for s in seeds)
            + "; best epoch " + ", ".join(str(info[f"{name} {s}"]["best_epoch"])
                                          for s in seeds))

    seen_seeds = e16.SEEN_SEEDS[:1] if args.smoke else e16.SEEN_SEEDS
    fold_seeds = e16.FOLD_SEEDS[:1] if args.smoke else e16.FOLD_SEEDS
    n_folds = 1 if args.smoke else len(spec["station"]["folds"])
    run("seen", R, np.zeros(len(codes), bool), seen_seeds,
        f"E018, release model on all {len(codes)} stations, one panel per seed\n"
        "trained 2010 to 2024 less 2014 and 2017; validation 2014 and 2017", "E018_seen.png")
    for f in range(n_folds):
        held = fold_of == f
        Rf = R.copy()
        Rf[:, :, held] = np.nan
        run(f"fold{f + 1}", Rf, held, fold_seeds,
            f"E018, network trained without station group {f + 1} ({int(held.sum())} "
            f"stations)\ntrained on the other {int((~held).sum())}; validation 2014 and "
            f"2017 at those stations", f"E018_fold{f + 1}.png")
        del Rf

    # scoring, once
    target = sp.VAL if args.smoke else sp.TEST
    if not args.smoke:
        del R
        _, obs, _, _, _, _, _, _ = fd.load(SPLITS, drivers=DRIVERS, lock_test=False, log=log)
        R = (obs - pyiri).astype(np.float64)
        del obs
    rows = np.flatnonzero(valid & (lab == target))
    years = spec["year"][target]
    log(("SMOKE: validation years in place of the test years, not a result"
         if args.smoke else "scoring the test years") + f" {years}; {rows.size} hours")
    corr = {"v1": ens(v1_seen, X1t, rows), "v2": ens(v2_nets["seen"], X2t, rows)}
    corr["v1_new"] = np.full_like(corr["v1"], np.nan)
    corr["v2_new"] = np.full_like(corr["v1"], np.nan)
    dist = np.zeros(len(codes))
    for f in range(len(spec["station"]["folds"])):
        held = fold_of == f
        nets1, _ = e17.load_nets(V1, f"fold{f + 1}", e16.FOLD_SEEDS, X_raw.shape[1])
        corr["v1_new"][:, :, held] = ens(nets1, X1t, rows)[:, :, held]
        if f < n_folds:
            corr["v2_new"][:, :, held] = ens(v2_nets[f"fold{f + 1}"], X2t, rows)[:, :, held]
        for k in np.flatnonzero(held):
            dist[k] = min(great_circle(lat[k], lon[k], lat[t], lon[t])
                          for t in np.flatnonzero(~held))

    h = hours[rows]
    one = np.ones((rows.size, len(codes)), bool)
    col = lambda m: np.broadcast_to(np.asarray(m)[:, None], one.shape)   # noqa: E731
    stn = lambda m: np.broadcast_to(np.asarray(m)[None, :], one.shape)   # noqa: E731
    f81 = X_raw[rows][:, groups == "f107_81"][:, 0]
    kp = pd.read_parquet(DRIVERS).set_index("datetime").kp.reindex(hours).to_numpy()[rows]
    lo, hi = spec["storm_window_hours"]
    peaks = [pd.Timestamp(s["t_min"]) for s in spec["storms"] if s["split"] == target]
    in_g1 = e8.windows(h, peaks, lo, hi)[0]
    quiet = ~e8.windows(h, [pd.Timestamp(s["t_min"]) for s in spec["storms"]], lo, hi)[0] \
        & (kp < e8.QUIET_KP)
    qd = e12.qd_lat(lat, lon)[0]
    band = e12.band_of(qd)
    first, last = str(years[0]), str(years[-1])
    high = f"{first} above {HIGH_FLUX:g} sfu"
    readouts = {
        "all": (one, MIN_N),
        **{str(y): (col(h.year == y), MIN_N) for y in years},
        high: (col((h.year == years[0]) & (f81 > HIGH_FLUX)), MIN_N),
        "quiet": (col(quiet), MIN_N), "G1": (col(in_g1), MIN_N_STORM),
        **{f"QD {b}": (stn(band == b), MIN_N) for b in ("low", "mid", "high")},
        "QD polar cap": (stn(np.abs(qd) >= e17.POLAR_QD), MIN_N),
        "new, under 500 km": (stn(dist < e17.DIST_EDGES[0]), MIN_N),
        "new, 500-1500 km": (stn((dist >= e17.DIST_EDGES[0]) & (dist < e17.DIST_EDGES[1])),
                             MIN_N),
        "new, over 1500 km": (stn(dist >= e17.DIST_EDGES[1]), MIN_N),
    }
    log(f"hours in {high}: {int(((h.year == years[0]) & (f81 > HIGH_FLUX)).sum())}")

    out_rows, summary = [], {}
    for i, p in enumerate(g.PARAMS):
        Ro = R[i][rows]
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit_all, lt)
        err = {"0": Ro, "2": Ro - e4.offset(2, g1, o2, o3, lt)[rows]}
        for k in ("v1", "v2", "v1_new", "v2_new"):
            err[k] = Ro - corr[k][:, i, :]
        for name, (mask, min_n) in readouts.items():
            res = {k: e5.per_station_rmse(e, mask) for k, e in err.items()}
            rm = {k: v[0] for k, v in res.items()}
            bs = {k: v[2] for k, v in res.items()}
            # equal in a full run; a smoke run has v2 fold networks for fold 1 only
            n = np.minimum(res["0"][1], res["v2_new"][1])
            s = e17.summarize(rm, bs, n, min_n, KEYS)
            summary[f"{p} {name}"] = s
            if s["scored"] == 0:
                log(f"{p} {name}: no station scored")
                continue
            log(f"{p} {name}: {s['scored']} stations scored")
            for k in KEYS:
                x = s[k]
                beats = ", ".join(f"beats {j} at {x[f'beats_{j}']}" for j in KEYS if j != k)
                log(f"  {k:>6}: median {x['median']:.3f} {UNITS[p]}, share of rung-0 MSE "
                    f"removed {x['share_rung0']:+.3f}, median bias {x['median_bias']:+.3f}; "
                    f"{beats}")
            for k in KEYS:
                for st in range(len(codes)):
                    out_rows.append({"readout": name, "param": p, "station": codes[st],
                                     "model": k, "n": int(res[k][1][st]),
                                     "rmse": float(rm[k][st]) if res[k][1][st] else np.nan,
                                     "bias": float(bs[k][st]) if res[k][1][st] else np.nan,
                                     "qd": float(qd[st]), "fold": int(fold_of[st]) + 1,
                                     "nearest_train_km": float(dist[st])})

    def compare(p, name, a, b):
        """(n, k, wins of a over b, wins of b over a, median a, median b)."""
        s = summary[f"{p} {name}"]
        n = s.get("scored", 0)
        if n == 0:
            return 0, 0, 0, 0, np.nan, np.nan
        return (n, e5.k_needed(n), s[a][f"beats_{b}"], s[b][f"beats_{a}"],
                s[a]["median"], s[b]["median"])

    tag = "SMOKE " if args.smoke else ""
    n, k, w2, w1, m2, m1 = compare("hmF2", high, "v2", "v1")
    holds = n > 0 and m2 < m1 and w2 >= k
    outcome = "holds" if holds else "refuted" if w2 <= n / 2 else "inconclusive"
    log(f"{tag}HYPOTHESIS hmF2 {high}: v2 median {m2:.3f} against v1 {m1:.3f}, v2 beats v1 "
        f"at {w2} of {n} (need {k}) -> {outcome}")
    guards_ok = True
    for p, name in (("foF2", "all"), ("foF2", last), ("hmF2", last)):
        n, k, w2, w1, m2, m1 = compare(p, name, "v2", "v1")
        fail = n > 0 and w1 >= k
        guards_ok &= not fail
        log(f"{tag}GUARD {p} {name}: v1 beats v2 at {w1} of {n} (fails at {k}); medians v2 "
            f"{m2:.3f}, v1 {m1:.3f} -> {'FAIL' if fail else 'pass'}")
    ship = "v2" if holds and guards_ok else "v1"
    log(f"{tag}SHIP: {ship}")
    for p in g.PARAMS:
        for a, b in (("v2", "2"), ("v2_new", "0")):
            n, k, wa, wb, ma, mb = compare(p, "all", a, b)
            log(f"{tag}REPORTED {p} all: {a} median {ma:.3f} against {b} {mb:.3f}, beats it "
                f"at {wa} of {n} (need {k}) -> {'holds' if ma < mb and wa >= k else 'no'}")

    pd.DataFrame(out_rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"smoke": args.smoke, "summary": summary, "hypothesis": outcome,
                   "guards_pass": bool(guards_ok), "ship": ship, "training": info,
                   "input_stats": stats2}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
