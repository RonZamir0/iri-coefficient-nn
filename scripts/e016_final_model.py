"""E016, the final model of D20, trained on the final dataset and read out on validation.

The seen model (5 seeds, mean correction) on all 103 stations, and one
network per v4 fold without that fold's stations (3 seeds each), for the
new-site readout. Test-year labels are blanked on load and never read; the
scorecard reads them once, afterwards. Loss curves log train and validation
only (D20). The protocol is fixed in brain/experiments/E016_final_model.md.

    PYTHONPATH=src python3 scripts/e016_final_model.py --out data/e016
    PYTHONPATH=src python3 scripts/e016_final_model.py --smoke --out <scratch>

A smoke run trains one seed for 3 epochs, the seen model and fold 1 only,
and writes its curves to --out; its readout is not a result.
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
import final_data as fd                                  # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from training_plots import plot_training                 # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEEN_SEEDS, FOLD_SEEDS = (0, 1, 2, 3, 4), (0, 1, 2)
PINS = {"foF2": {0: 1.125, 2: 1.077}, "hmF2": {0: 32.518, 2: 31.729}}     # E015
MIN_SCORED = 100
UNITS = {"foF2": "MHz", "hmF2": "km"}


def summarize(rmse: dict, n: np.ndarray) -> dict:
    """Median and mean across scored stations, share of rung 0's MSE removed,
    and for every pair of models the count of stations where one beats the other."""
    ok = n >= MIN_SCORED
    out = {"scored": int(ok.sum())}
    for k, r in rmse.items():
        x = {"median": float(np.median(r[ok])), "mean": float(r[ok].mean()),
             "share_rung0": float(np.median(1 - (r[ok] / rmse[0][ok]) ** 2))}
        for j in rmse:
            if j != k:
                x[f"beats_{j}"] = int((r[ok] < rmse[j][ok]).sum())
        out[str(k)] = x
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/e016")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plots", default=None,
                    help="curve folder; brain/experiments/training, or --out in a smoke run")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plots = args.plots or (args.out if args.smoke else "brain/experiments/training")
    torch.set_num_threads(os.cpu_count() or 1)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    t_start = time.time()

    hours, obs, pyiri, fsh, codes, lat, lon, spec = fd.load(lock_test=True, log=log)
    locked = hours.year.isin(spec["year"][sp.TEST])
    n_leak = int(np.isfinite(obs[:, locked]).sum())
    log(f"check test-year labels finite: {n_leak} -> {'match' if n_leak == 0 else 'MISMATCH'}")
    if n_leak:
        sys.exit("a test-year label is readable; stop")
    R = (obs - pyiri).astype(np.float64)
    del obs
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    fit_all = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    val_all = np.broadcast_to((lab == sp.VAL)[:, None], lt.shape)

    ok = True
    for i, p in enumerate(g.PARAMS):
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit_all, lt)
        for k, want in PINS[p].items():
            r, n, _ = e5.per_station_rmse(R[i] - e4.offset(k, g1, o2, o3, lt), val_all)
            med = round(float(np.median(r[n >= MIN_SCORED])), 3)
            ok &= med == want
            log(f"check E015 pin rung {k} {p}: validation median {med:.3f} against "
                f"{want:.3f} -> {'match' if med == want else 'MISMATCH'}")
    fsh = np.array(fsh)                  # a writable copy of the cache's memory map
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check F_SH mode 0: max |value - 1| {m0:.2e}")
    if not ok:
        sys.exit("check failed; stop and find out why")

    X_raw, groups = fd.inputs(hours)
    valid = np.isfinite(X_raw).all(1) & np.isfinite(pyiri).all((0, 2))
    any_label = np.isfinite(R).any((0, 2))
    tr0, va0 = valid & (lab == sp.TRAIN), valid & (lab == sp.VAL)
    X, stats = e5.standardize(X_raw, groups, np.flatnonzero(tr0 & any_label))
    rows_out = np.flatnonzero(va0)
    log(f"stations {len(codes)}, inputs {X.shape[1]}, train hours {int((tr0 & any_label).sum())}, "
        f"validation hours {rows_out.size}, hours dropped for missing inputs or PyIRI "
        f"{int((~valid).sum())}")

    Xt = torch.from_numpy(X.astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - hours.year[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    to_t = lambda a: torch.from_numpy(                              # noqa: E731
        np.ascontiguousarray(a.transpose(1, 0, 2)).astype(np.float32))

    fold_of = np.full(len(codes), -1)
    for f, fold in enumerate(spec["station"]["folds"]):
        for c in fold:
            fold_of[codes.index(c)] = f
    assert (fold_of >= 0).all(), "a station is in no fold"

    epochs = 3 if args.smoke else e5.MAX_EPOCHS
    info, corr = {}, {}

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
        c0 = e5.correction(e5.Net(X.shape[1], sd), Xt, F_of, rows_out)
        log(f"check untrained network: max |correction| {np.abs(c0).max():.2e}")
        if np.abs(c0).max() > 1e-6:
            sys.exit("untrained network is not rung 0; stop")
        curves = {}
        for seed in seeds:
            t0 = time.time()
            net, best_ep, curve = e5.train(seed, Xt, F_of, Rt, tr, va, var, sd, epochs,
                                           log, monitor={"train": tr})
            info[f"{name} {seed}"] = {"best_epoch": best_ep, "epochs_run": curve[-1]["epoch"],
                                      "best_val": min(c["val"] for c in curve),
                                      "minutes": (time.time() - t0) / 60}
            curves[f"seed {seed}"] = pd.DataFrame(curve)
            curves[f"seed {seed}"].to_csv(
                os.path.join(args.out, f"curve_{name}_seed{seed}.csv"), index=False)
            torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                        "groups": groups.tolist(), "codes": codes, "scale": sd.tolist(),
                        "held_out": [codes[c] for c in np.flatnonzero(held)],
                        "splits": fd.SPLITS, "window_days": fd.WINDOW_DAYS},
                       os.path.join(args.out, f"model_{name}_seed{seed}.pt"))
            corr[name, seed] = e5.correction(net, Xt, F_of, rows_out)
            log(f"  {name} seed {seed}: {info[f'{name} {seed}']['minutes']:.1f} min")
        plot_training(curves, title + (" (smoke)" if args.smoke else ""),
                      os.path.join(plots, png))
        log(f"VAL {name}: best validation loss by seed "
            + ", ".join(f"{info[f'{name} {s}']['best_val']:.4f}" for s in seeds)
            + "; best epoch " + ", ".join(str(info[f"{name} {s}"]["best_epoch"])
                                          for s in seeds))

    seen_seeds = SEEN_SEEDS[:1] if args.smoke else SEEN_SEEDS
    fold_seeds = FOLD_SEEDS[:1] if args.smoke else FOLD_SEEDS
    n_folds = 1 if args.smoke else len(spec["station"]["folds"])
    run("seen", R, np.zeros(len(codes), bool), seen_seeds,
        f"E016, final model on all {len(codes)} stations, one panel per seed\n"
        "trained 2010 to 2022 less 2014 and 2017; validation 2014 and 2017",
        "E016_seen.png")
    for f in range(n_folds):
        held = fold_of == f
        Rf = R.copy()
        Rf[:, :, held] = np.nan
        run(f"fold{f + 1}", Rf, held, fold_seeds,
            f"E016, network trained without station group {f + 1} ({int(held.sum())} "
            f"stations)\ntrained on the other {int((~held).sum())}; validation 2014 and "
            f"2017 at those stations", f"E016_fold{f + 1}.png")
        del Rf

    # readout on validation hours
    log("readout on " + ("SMOKE validation, not a result" if args.smoke else "validation years"))
    yr = hours.year.to_numpy()[rows_out]
    in_g1 = np.zeros(hours.size, bool)
    lo, hi = spec["storm_window_hours"]
    for s in spec["storms"]:
        if s["split"] == sp.VAL:
            t = pd.Timestamp(s["t_min"])
            in_g1 |= (hours >= t + pd.Timedelta(hours=lo)) & (hours <= t + pd.Timedelta(hours=hi))
    readouts = {"all": np.ones(rows_out.size, bool),
                **{str(y): yr == y for y in spec["year"][sp.VAL]},
                "G1": in_g1[rows_out]}
    rows, summary = [], {}
    for i, p in enumerate(g.PARAMS):
        Ro = R[i][rows_out]
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit_all, lt)
        err = {k: Ro - e4.offset(k, g1, o2, o3, lt)[rows_out] for k in (0, 2, 3)}
        err["rung1_new"] = Ro.copy()
        err["new"] = Ro.copy()
        for f in range(n_folds):
            held = fold_of == f
            g1f, _, _, _ = e4.fit_offsets(R[i], fit_all & ~held[None, :], lt)
            err["rung1_new"][:, held] = Ro[:, held] - g1f
            c = np.mean([corr[f"fold{f + 1}", s][:, i, :] for s in fold_seeds], 0)
            err["new"][:, held] = Ro[:, held] - c[:, held]
        if n_folds < len(spec["station"]["folds"]):
            err["new"][:, fold_of >= n_folds] = np.nan
        for s in seen_seeds:
            err[f"seed{s}"] = Ro - corr["seen", s][:, i, :]
        err["seen"] = Ro - np.mean([corr["seen", s][:, i, :] for s in seen_seeds], 0)
        for name, m in readouts.items():
            score = np.broadcast_to(m[:, None], Ro.shape)
            res = {k: e5.per_station_rmse(e, score) for k, e in err.items()}
            n = res[0][1]
            seen_keys = [0, 2, 3, "seen"] + [f"seed{s}" for s in seen_seeds]
            s_seen = summarize({k: res[k][0] for k in seen_keys}, n)
            n_new = res["new"][1]
            s_new = summarize({0: res[0][0], 1: res["rung1_new"][0], "new": res["new"][0]},
                              np.where(np.isfinite(res["new"][0]) & (n_new > 0), n_new, 0))
            summary[f"{p} {name} seen"], summary[f"{p} {name} new"] = s_seen, s_new
            for k, (r, nk, b) in res.items():
                for c in range(len(codes)):
                    rows.append({"readout": name, "param": p, "station": codes[c],
                                 "fold": int(fold_of[c]) + 1, "model": str(k),
                                 "n": int(nk[c]), "rmse": float(r[c]) if nk[c] else np.nan,
                                 "bias": float(b[c]) if nk[c] else np.nan})
            for tag, s in (("seen", s_seen), ("new sites", s_new)):
                log(f"{p} {name}, {tag}: {s['scored']} stations scored")
                for k, x in s.items():
                    if k == "scored":
                        continue
                    beats = ", ".join(f"beats {j[6:]} at {v}" for j, v in x.items()
                                      if j.startswith("beats_") and not j[6:].startswith("seed")
                                      and not (k.startswith("seed") and j[6:] not in ("0", "2")))
                    log(f"  {k:>9}: median {x['median']:.3f} {UNITS[p]}, mean {x['mean']:.3f}, "
                        f"share of rung-0 MSE removed {x['share_rung0']:+.3f}; {beats}")

    verdict = {}
    for p in g.PARAMS:
        for tag, model, bar in (("seen", "seen", "2"), ("new", "new", "0")):
            s = summary[f"{p} all {tag}"]
            n, x = s["scored"], s[model]
            k = e5.k_needed(n)
            wins = x[f"beats_{bar}"]
            passed = x["median"] < s[bar]["median"] and wins >= k
            outcome = "holds" if passed else "refuted" if wins <= n / 2 else "inconclusive"
            verdict[f"{p} {tag}"] = outcome
            label = "HYPOTHESIS" if (p, tag) == ("foF2", "seen") else "SECONDARY"
            log(f"{label} {p} {tag}: median {x['median']:.3f} against rung {bar} "
                f"{s[bar]['median']:.3f}, beats rung {bar} at {wins} of {n} (need {k}) "
                f"-> {outcome}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "training": info,
                   "input_stats": stats}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
