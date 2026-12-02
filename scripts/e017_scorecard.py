"""E017, the final model's scorecard: E016's networks scored once on the test years.

Reads the test years 2023 and 2024, which no earlier record has read, so it
is run once per model version, when the user says so. A smoke run scores the
validation years instead and never loads test labels. The protocol is fixed
in brain/experiments/E017_scorecard.md.

    PYTHONPATH=src python3 scripts/e017_scorecard.py --smoke --out <scratch>
    PYTHONPATH=src python3 scripts/e017_scorecard.py --out data/e017
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e004_baselines as e4                              # noqa: E402
import e005_first_network as e5                          # noqa: E402
import e008_activity_classes as e8                       # noqa: E402
import e011_storm_window as e11                          # noqa: E402
import e012_latitude_regime as e12                       # noqa: E402
import e016_final_model as e16                           # noqa: E402
import final_data as fd                                  # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from iricoeff.stations import great_circle               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

MIN_N, MIN_N_STORM = 100, 50
N_BOOT = 1000
POLAR_QD = 75.0
F107_EDGES = (150.0, 200.0)
DIST_EDGES = (500.0, 1500.0)
UNITS = {"foF2": "MHz", "hmF2": "km"}
SEEN = ("0", "2", "3", "seen")
NEW = ("0", "1", "new")


def load_nets(folder, name, seeds, n_in):
    nets, stats = [], None
    for s in seeds:
        ck = torch.load(os.path.join(folder, f"model_{name}_seed{s}.pt"), weights_only=False)
        net = e5.Net(n_in, np.array(ck["scale"]))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        nets.append(net)
        stats = ck["input_stats"]
    return nets, stats


def summarize(rmse: dict, bias: dict, n, min_n, keys) -> dict:
    ok = n >= min_n
    out = {"scored": int(ok.sum())}
    if not ok.any():
        return out
    for k in keys:
        x = {"median": float(np.median(rmse[k][ok])), "mean": float(rmse[k][ok].mean()),
             "share_rung0": float(np.median(1 - (rmse[k][ok] / rmse["0"][ok]) ** 2)),
             "median_bias": float(np.median(bias[k][ok]))}
        for j in keys:
            if j != k:
                x[f"beats_{j}"] = int((rmse[k][ok] < rmse[j][ok]).sum())
        out[k] = x
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="data/e016")
    ap.add_argument("--out", default="data/e017")
    ap.add_argument("--smoke", action="store_true",
                    help="score the validation years; test labels stay blank")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = lambda s: print(s, flush=True)                            # noqa: E731
    target = sp.VAL if args.smoke else sp.TEST

    hours, obs, pyiri, fsh, codes, lat, lon, spec = fd.load(lock_test=args.smoke, log=log)
    R = (obs - pyiri).astype(np.float64)
    del obs
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    fit_all = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    val_all = np.broadcast_to((lab == sp.VAL)[:, None], lt.shape)

    # checks before the test set is touched
    ok = True
    for i, p in enumerate(g.PARAMS):
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit_all, lt)
        for k, want in e16.PINS[p].items():
            r, n, _ = e5.per_station_rmse(R[i] - e4.offset(k, g1, o2, o3, lt), val_all)
            med = round(float(np.median(r[n >= MIN_N])), 3)
            ok &= med == want
            log(f"check E015 pin rung {k} {p}: {med:.3f} against {want:.3f} -> "
                f"{'match' if med == want else 'MISMATCH'}")
    X_raw, groups = fd.inputs(hours)
    valid = np.isfinite(X_raw).all(1) & np.isfinite(pyiri).all((0, 2))
    tr0 = valid & (lab == sp.TRAIN) & np.isfinite(R).any((0, 2))
    X, stats = e5.standardize(X_raw, groups, np.flatnonzero(tr0))
    seen_nets, saved = load_nets(args.models, "seen", e16.SEEN_SEEDS, X.shape[1])
    same = all(np.allclose(stats[k], saved[k], rtol=0, atol=0) for k in stats) \
        and set(stats) == set(saved)
    ok &= same
    log(f"check input statistics against E016's saved ones -> {'match' if same else 'MISMATCH'}")

    fsh = np.array(fsh)
    Xt = torch.from_numpy(X.astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - hours.year[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    ens = lambda nets, rows: np.mean(                                # noqa: E731
        [e5.correction(n, Xt, F_of, rows) for n in nets], 0)

    rows_val = np.flatnonzero(valid & (lab == sp.VAL))
    c_val = ens(seen_nets, rows_val)
    e016 = json.load(open(os.path.join(args.models, "summary.json")))["summary"]
    for i, p in enumerate(g.PARAMS):
        r, n, _ = e5.per_station_rmse(R[i][rows_val] - c_val[:, i, :],
                                      np.ones((rows_val.size, len(codes)), bool))
        med = round(float(np.median(r[n >= MIN_N])), 3)
        want = round(e016[f"{p} all seen"]["seen"]["median"], 3)
        ok &= med == want
        log(f"check seen ensemble validation median {p}: {med:.3f} against E016 "
            f"{want:.3f} -> {'match' if med == want else 'MISMATCH'}")
    if not ok:
        sys.exit("check failed; stop before scoring")

    # the scored hours
    rows = np.flatnonzero(valid & (lab == target))
    log(("SMOKE: validation years in place of the test years, not a result"
         if args.smoke else "scoring the test years") + f"; {rows.size} hours")
    c_seen = ens(seen_nets, rows)
    fold_of = np.full(len(codes), -1)
    for f, fold in enumerate(spec["station"]["folds"]):
        for c in fold:
            fold_of[codes.index(c)] = f
    c_new = np.full_like(c_seen, np.nan)
    dist = np.zeros(len(codes))
    for f in range(len(spec["station"]["folds"])):
        held = fold_of == f
        nets, _ = load_nets(args.models, f"fold{f + 1}", e16.FOLD_SEEDS, X.shape[1])
        c_new[:, :, held] = ens(nets, rows)[:, :, held]
        for c in np.flatnonzero(held):
            dist[c] = min(great_circle(lat[c], lon[c], lat[t], lon[t])
                          for t in np.flatnonzero(~held))

    # readout masks, (row, station)
    h = hours[rows]
    one = np.ones((rows.size, len(codes)), bool)
    col = lambda m: np.broadcast_to(np.asarray(m)[:, None], one.shape)   # noqa: E731
    stn = lambda m: np.broadcast_to(np.asarray(m)[None, :], one.shape)   # noqa: E731
    drv = pd.read_parquet(fd.DRIVERS).set_index("datetime")
    kp = drv.kp.reindex(hours).to_numpy()[rows]
    f107 = drv.f107.resample("1D").first().reindex(h.floor("D")).to_numpy()
    events = [s for s in spec["storms"] if s["split"] == target]
    peaks = [pd.Timestamp(s["t_min"]) for s in events]
    lo, hi = spec["storm_window_hours"]
    in_g1, unit = e8.windows(h, peaks, lo, hi)
    lag = np.full(rows.size, np.nan)
    for j, t in enumerate(peaks):
        lag[unit == j] = ((h[unit == j] - t) / pd.Timedelta(hours=1)).to_numpy()
    all_peaks = [pd.Timestamp(s["t_min"]) for s in spec["storms"]]
    quiet = ~e8.windows(h, all_peaks, lo, hi)[0] & (kp < e8.QUIET_KP)
    may = [j for j, s in enumerate(events) if s["t_min"].startswith("2024-05")]
    big = max(may or range(len(events)), key=lambda j: events[j]["kp_max"])
    qd = e12.qd_lat(lat, lon)[0]
    band = e12.band_of(qd)
    ltf = (h.hour.to_numpy()[:, None] + lon[None, :] / 15.0) % 24
    readouts = {
        "all": (one, MIN_N),
        **{str(y): (col(h.year == y), MIN_N) for y in spec["year"][target]},
        "quiet": (col(quiet), MIN_N),
        "G1": (col(in_g1), MIN_N_STORM),
        **{f"G1 {k}": (col(in_g1 & (lag >= a) & (lag < b if k != "recovery" else lag <= b)),
                       MIN_N_STORM) for k, (a, b) in e11.PHASES.items()},
        f"event {events[big]['t_min'][:10]}": (col(unit == big), MIN_N_STORM),
        "F10.7 < 150": (col(f107 < F107_EDGES[0]), MIN_N),
        "F10.7 150-200": (col((f107 >= F107_EDGES[0]) & (f107 < F107_EDGES[1])), MIN_N),
        "F10.7 >= 200": (col(f107 >= F107_EDGES[1]), MIN_N),
        "day": ((ltf >= 8) & (ltf < 16), MIN_N),
        "night": ((ltf >= 20) | (ltf < 4), MIN_N),
        **{f"QD {b}": (stn(band == b), MIN_N) for b in ("low", "mid", "high")},
        "QD polar cap": (stn(np.abs(qd) >= POLAR_QD), MIN_N),
        "new, under 500 km": (stn(dist < DIST_EDGES[0]), MIN_N),
        "new, 500-1500 km": (stn((dist >= DIST_EDGES[0]) & (dist < DIST_EDGES[1])), MIN_N),
        "new, over 1500 km": (stn(dist >= DIST_EDGES[1]), MIN_N),
    }

    out_rows, summary, cis = [], {}, {}
    for i, p in enumerate(g.PARAMS):
        Ro = R[i][rows]
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit_all, lt)
        err = {str(k): Ro - e4.offset(k, g1, o2, o3, lt)[rows] for k in (0, 2, 3)}
        err["seen"] = Ro - c_seen[:, i, :]
        err["new"] = Ro - c_new[:, i, :]
        err["1"] = Ro.copy()
        for f in range(len(spec["station"]["folds"])):
            held = fold_of == f
            g1f = e4.fit_offsets(R[i], fit_all & ~held[None, :], lt)[0]
            err["1"][:, held] = Ro[:, held] - g1f
        for name, (mask, min_n) in readouts.items():
            res = {k: e5.per_station_rmse(e, mask) for k, e in err.items()}
            rm = {k: v[0] for k, v in res.items()}
            bs = {k: v[2] for k, v in res.items()}
            n = res["0"][1]
            for tag, keys in (("seen", SEEN), ("new", NEW)):
                if name.startswith("new,") and tag == "seen":
                    continue
                s = summarize(rm, bs, n, min_n, keys)
                summary[f"{p} {name} {tag}"] = s
                if s["scored"] == 0:
                    log(f"{p} {name}, {tag}: no station scored")
                    continue
                log(f"{p} {name}, {tag}: {s['scored']} stations scored")
                for k in keys:
                    x = s[k]
                    beats = ", ".join(f"beats {j} at {x[f'beats_{j}']}" for j in keys if j != k)
                    log(f"  {k:>5}: median {x['median']:.3f} {UNITS[p]}, mean {x['mean']:.3f}, "
                        f"share of rung-0 MSE removed {x['share_rung0']:+.3f}, median bias "
                        f"{x['median_bias']:+.3f}; {beats}")
            for k in err:
                for c in range(len(codes)):
                    out_rows.append({"readout": name, "param": p, "station": codes[c],
                                     "model": k, "n": int(res[k][1][c]),
                                     "rmse": float(rm[k][c]) if res[k][1][c] else np.nan,
                                     "bias": float(bs[k][c]) if res[k][1][c] else np.nan,
                                     "qd": float(qd[c]), "fold": int(fold_of[c]) + 1,
                                     "nearest_train_km": float(dist[c])})
        # 95% interval on each model's median RMSE over G1, resampling events
        per = {k: np.stack([e4.sse_n(e, col(unit == j))[:2] for j in range(len(events))])
               for k, e in err.items()}
        rng = np.random.default_rng(0)
        meds = {k: [] for k in err}
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(events), len(events))
            for k in err:
                sse_b, n_b = per[k][pick].sum(0)
                good = n_b >= MIN_N_STORM
                if good.any():
                    meds[k].append(np.median(np.sqrt(sse_b[good] / n_b[good])))
        cis[p] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                  for k, v in meds.items()}
        log(f"{p} G1, 95% interval of the median RMSE over {len(events)} events: " + ", ".join(
            f"{k} {a:.3f} to {b:.3f}" for k, (a, b) in cis[p].items()))

    verdict = {}
    for p in g.PARAMS:
        for name, tag, model, bar in (("all", "seen", "seen", "2"), ("all", "new", "new", "0"),
                                      ("G1", "seen", "seen", "2")):
            s = summary[f"{p} {name} {tag}"]
            n, x = s["scored"], s[model]
            k = e5.k_needed(n)
            wins = x[f"beats_{bar}"]
            passed = x["median"] < s[bar]["median"] and wins >= k
            outcome = "holds" if passed else "refuted" if wins <= n / 2 else "inconclusive"
            verdict[f"{p} {name} {tag}"] = outcome
            label = "HYPOTHESIS" if (p, name, tag) == ("foF2", "all", "seen") else "SECONDARY"
            log(f"{'SMOKE ' if args.smoke else ''}{label} {p} {name} {tag}: median "
                f"{x['median']:.3f} against rung {bar} {s[bar]['median']:.3f}, beats rung "
                f"{bar} at {wins} of {n} (need {k}) -> {outcome}")

    pd.DataFrame(out_rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"smoke": args.smoke, "summary": summary, "g1_median_ci": cis,
                   "verdict": verdict}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json")


if __name__ == "__main__":
    main()
