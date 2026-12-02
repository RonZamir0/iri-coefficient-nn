"""E005, the first network: variant D on the year split.

PyIRI plus a spherical-harmonic correction at lmax 8, predicted by an MLP from a
flattened 72 h window of causal drivers (D11 and its addendum). One model for
all 49 stations, trained on the year split's train hours, early-stopped on 2017
and scored in 2014 and 2019 against rungs 0 to 3. The protocol is frozen in
brain/experiments/E005_first_network.md; this script implements that and
nothing else.

    PYTHONPATH=src python3 scripts/e005_first_network.py --out data/e005
    PYTHONPATH=src python3 scripts/e005_first_network.py --smoke   # no test readout

Training curves go to brain/experiments/training/E005_year.png (the --out
folder in a smoke run), drawn by scripts/training_plots.py. A smoke run logs no
test loss.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e004_baselines as e4                              # noqa: E402
from iricoeff import splits as sp                        # noqa: E402
from training_plots import plot_training                 # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

YEARS = e4.YEARS
LMAX, N_MODES = 8, 81
HIDDEN = 64
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 256
MAX_EPOCHS, PATIENCE = 200, 20
SEEDS = (0, 1, 2)
MIN_SCORED = 100
ALPHA = 0.05
F107_SWITCH_UT = 21          # the day's F10.7 is used from this UT hour on
N_DAYS_F107, N_KP, N_HOURLY = 4, 24, 72
E004_YEAR = {"foF2": {0: 1.094, 2: 1.060}, "hmF2": {0: 30.559, 2: 30.090}}
RUNGS = (0, 1, 2, 3)


# ----------------------------------------------------------------- data


def load_all_with_basis(labels, codes, lat, lon, drivers, years=YEARS):
    """E004's loader, also keeping each month's own SH basis at lmax 8.

    Returns hours, obs and pyiri (param, hour, station), and fsh
    (month index, UT, station, mode) float32 with month index
    (year - years[0]) * 12 + month - 1.
    """
    hours = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    obs = np.full((len(g.PARAMS), hours.size, len(codes)), np.nan)
    pyiri = np.full_like(obs, np.nan)
    fsh = np.empty((len(years) * 12, 24, len(codes), N_MODES), dtype=np.float32)
    drv = pd.read_parquet(drivers).set_index("datetime").reindex(hours)
    off = 0
    for year in years:
        n = int(((hours >= f"{year}-01-01") & (hours < f"{year + 1}-01-01")).sum())
        cols = [i for i, c in enumerate(codes)
                if os.path.exists(os.path.join(labels, f"{c}_{year}.parquet"))]
        if cols:
            paths = [os.path.join(labels, f"{codes[i]}_{year}.parquet") for i in cols]
            o = g.load_labels(paths, year)[0]
            obs[:, off:off + n, cols] = o
        f107 = drv.f107.values[off:off + n].reshape(-1, 24)[:, 0]
        p, F, _ = g.pyiri_shipped(year, lat, lon, f107)
        pyiri[:, off:off + n] = p
        for (y, m), F_SH in F.items():
            fsh[(y - years[0]) * 12 + m - 1] = F_SH[:N_MODES].transpose(1, 2, 0)
        off += n
        print(f"  loaded {year}", flush=True)
    return hours, obs, pyiri, fsh


def driver_features(drivers: str, hours: pd.DatetimeIndex):
    """The 175 causal inputs per label hour, unstandardized, and their groups.

    Rows of the OMNI2 file are addressed by position on a full hourly grid, so
    'row H - 1' is the previous hour whatever the label hour.
    """
    d = pd.read_parquet(drivers).set_index("datetime")
    grid = pd.date_range(d.index.min(), d.index.max(), freq="h")
    d = d.reindex(grid)
    pos = grid.get_indexer(hours)
    if (pos < 0).any() or pos.min() < 24 * 120:
        raise ValueError("drivers do not cover the label hours with padding")

    dst, ae, kp = d.dst.to_numpy(), np.log1p(d.ae.to_numpy()), d.kp.to_numpy()
    lag = np.arange(N_HOURLY)
    X_dst = dst[pos[:, None] - 1 - lag]
    X_ae = ae[pos[:, None] - 1 - lag]
    b0 = pos - (hours.hour.to_numpy() % 3) - 3
    X_kp = kp[b0[:, None] - 3 * np.arange(N_KP)]

    daily = d.f107.resample("1D").first()
    trail = daily.rolling(81, min_periods=60).mean()
    dstar = hours.floor("D") - pd.to_timedelta(
        (hours.hour < F107_SWITCH_UT).astype(int), unit="D")
    di = daily.index.get_indexer(dstar)
    X_f = daily.to_numpy()[di[:, None] - np.arange(N_DAYS_F107)]
    X_f81 = trail.to_numpy()[di][:, None]

    doy = hours.day_of_year.to_numpy()
    X_doy = np.stack([np.sin(2 * np.pi * doy / 365.25),
                      np.cos(2 * np.pi * doy / 365.25)], 1)
    blocks = {"f107": X_f, "f107_81": X_f81, "kp": X_kp, "dst": X_dst,
              "log1p_ae": X_ae, "doy": X_doy}
    X = np.concatenate(list(blocks.values()), 1)
    groups = np.concatenate([[k] * v.shape[1] for k, v in blocks.items()])
    return X, groups


def standardize(X, groups, fit_rows):
    """One mean and SD per index over train hours, shared by all its lags.

    Day-of-year sin and cos are already on a unit scale and are left as is.
    """
    X = X.copy()
    stats = {}
    for k in pd.unique(groups):
        if k == "doy":
            continue
        cols = groups == k
        v = X[fit_rows][:, cols]
        mu, sd = float(np.nanmean(v)), float(np.nanstd(v))
        X[:, cols] = (X[:, cols] - mu) / sd
        stats[k] = (mu, sd)
    return X, stats


# ---------------------------------------------------------------- model


class Net(torch.nn.Module):
    def __init__(self, n_in: int, scale: np.ndarray):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(n_in, HIDDEN), torch.nn.GELU(),
            torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.GELU())
        self.head = torch.nn.Linear(HIDDEN, len(g.PARAMS) * N_MODES)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, x, F):
        """x (B, n_in), F (B, station, mode) -> correction (B, param, station)."""
        dC = self.head(self.body(x)).view(-1, len(g.PARAMS), N_MODES)
        dC = dC * self.scale[None, :, None]
        return torch.einsum("bpk,bsk->bps", dC, F)


def masked_loss(corr, R, var):
    """D6: per-parameter masked MSE over present station-hours, over var_p, summed."""
    m = torch.isfinite(R)
    sq = torch.where(m, (torch.nan_to_num(R) - corr) ** 2, torch.zeros_like(corr))
    per = sq.sum((0, 2)) / m.sum((0, 2)).clamp(min=1)
    return (per / var).sum()


def correction(net, X, F_of, rows, chunk=2048):
    out = []
    with torch.no_grad():
        for i in range(0, rows.size, chunk):
            r = rows[i:i + chunk]
            out.append(net(X[r], F_of(r)))
    return torch.cat(out).numpy()          # (rows, param, station)


def pooled_loss(net, X, F_of, Rt, rows, var):
    """The D6 loss over a whole set, pooled over all its station-hours."""
    c = torch.from_numpy(correction(net, X, F_of, rows))
    R = Rt[rows]
    m = torch.isfinite(R)
    sq = torch.where(m, (torch.nan_to_num(R) - c) ** 2, torch.zeros_like(c))
    return float(((sq.sum((0, 2)) / m.sum((0, 2))) / var).sum())


def train(seed, X, F_of, Rt, tr, va, var, scale, max_epochs, log, monitor=None):
    """Train with early stopping on va. monitor maps a name to rows, or to
    (rows, labels) when that set is scored on other labels than Rt, whose
    pooled loss is logged after every epoch as "<name>_pooled"; it never
    affects training or stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(X.shape[1], scale)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    watch = lambda: {f"{k}_pooled": pooled_loss(net, X, F_of, *(  # noqa: E731
                         (v[1], v[0]) if isinstance(v, tuple) else (Rt, v)), var)
                     for k, v in (monitor or {}).items()}
    best = pooled_loss(net, X, F_of, Rt, va, var)
    best_state, best_epoch, curve = copy.deepcopy(net.state_dict()), 0, []
    curve.append({"epoch": 0, "train": pooled_loss(net, X, F_of, Rt, tr, var),
                  "val": best, **watch()})
    log(f"  seed {seed} epoch 0: train {curve[0]['train']:.4f} val {best:.4f}")
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        net.train()
        order = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, order.size, BATCH):
            b = order[i:i + BATCH]
            loss = masked_loss(net(X[b], F_of(b)), Rt[b], var)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        net.eval()
        v = pooled_loss(net, X, F_of, Rt, va, var)
        curve.append({"epoch": ep, "train_batch_mean": tot / nb, "val": v, **watch()})
        if v < best:
            best, best_state, best_epoch = v, copy.deepcopy(net.state_dict()), ep
        if ep % 5 == 0 or ep == 1:
            log(f"  seed {seed} epoch {ep}: train {tot / nb:.4f} val {v:.4f} "
                f"best {best:.4f} at {best_epoch} ({time.time() - t0:.1f} s)")
        if ep - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    log(f"  seed {seed}: stopped at epoch {ep}, best epoch {best_epoch}, val {best:.4f}")
    return net, best_epoch, curve


# -------------------------------------------------------------- scoring


def k_needed(n: int) -> int:
    return next(k for k in range(n + 1) if binom.sf(k - 1, n, 0.5) < ALPHA)


def per_station_rmse(err, score):
    sse, n, bias = e4.sse_n(err, score)
    return np.sqrt(sse / np.maximum(n, 1)), n, bias / np.maximum(n, 1)


def summarize(rmse: dict, n, ref_keys, min_n=MIN_SCORED):
    ok = n >= min_n
    out = {"scored": int(ok.sum())}
    for k, r in rmse.items():
        x = {"median": float(np.median(r[ok])), "mean": float(r[ok].mean()),
             "share_rung0": float(np.median(1 - (r[ok] / rmse[0][ok]) ** 2))}
        for j in ref_keys:
            if j != k:
                x[f"beats_{j}"] = int((r[ok] < rmse[j][ok]).sum())
        out[str(k)] = x
    return out


def print_block(title, s, unit):
    print(f"{title}: {s['scored']} stations scored")
    for k, x in s.items():
        if k == "scored":
            continue
        beats = ", ".join(f"beats {j.split('_')[1]} at {v}" for j, v in x.items()
                          if j.startswith("beats_"))
        print(f"  {k:>6}: median {x['median']:.3f} {unit}, mean {x['mean']:.3f}, "
              f"median share of rung-0 MSE removed {x['share_rung0']:+.3f}, {beats}")


# ----------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--drivers", default="data/drivers.parquet")
    ap.add_argument("--splits", default="splits/v1.json")
    ap.add_argument("--out", default="data/e005")
    ap.add_argument("--smoke", action="store_true",
                    help="one seed, 3 epochs, sanity checks only, no test readout")
    ap.add_argument("--plots", default=None,
                    help="training-curve folder; brain/experiments/training, or --out in a smoke run")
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
    hours, obs, pyiri, fsh = load_all_with_basis(args.labels, codes, lat, lon,
                                                 args.drivers)
    R = obs - pyiri
    log(f"stations {len(codes)}, hours {hours.size}, load {time.time() - t_start:.0f} s")

    # sanity: E002 pooled 2015 rung 0
    y15 = hours.year == 2015
    have_2015 = [i for i, c in enumerate(codes)
                 if os.path.exists(os.path.join(args.labels, f"{c}_2015.parquet"))]
    ok = True
    for i, p in enumerate(g.PARAMS):
        r = R[i][y15][:, have_2015]
        r = r[np.isfinite(r)]
        rmse = float(np.sqrt((r ** 2).mean()))
        match = r.size == e4.E002[p][0] and round(rmse, 3) == e4.E002[p][1]
        ok &= match
        log(f"check 2015 rung 0 {p}: n {r.size}, rmse {rmse:.3f} against E002 "
            f"n {e4.E002[p][0]}, rmse {e4.E002[p][1]} -> {'match' if match else 'MISMATCH'}")

    # sanity: E004 year-split medians on E004's own station-hours
    lab = sp.time_labels(spec, "year", hours).to_numpy()
    lt = (np.floor(hours.hour.values[:, None] + lon[None, :] / 15.0) % 24).astype(int)
    fit4 = np.broadcast_to((lab == sp.TRAIN)[:, None], lt.shape)
    test4 = np.broadcast_to((lab == sp.TEST)[:, None], lt.shape)
    for i, p in enumerate(g.PARAMS):
        g1, o2, o3, _ = e4.fit_offsets(R[i], fit4, lt)
        for k, want in E004_YEAR[p].items():
            r, n, _ = per_station_rmse(R[i] - e4.offset(k, g1, o2, o3, lt), test4)
            med = round(float(np.median(r[n >= MIN_SCORED])), 3)
            match = med == want
            ok &= match
            log(f"check E004 year rung {k} {p}: median {med:.3f} against {want:.3f} "
                f"-> {'match' if match else 'MISMATCH'}")

    # sanity: mode 0 of the basis is 1 everywhere
    m0 = float(np.abs(fsh[..., 0] - 1).max())
    ok &= m0 < 1e-6
    log(f"check F_SH mode 0: max |value - 1| {m0:.2e}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")

    # inputs and the cells every set and rung share
    X_raw, groups = driver_features(args.drivers, hours)
    have_pyiri = np.isfinite(pyiri).all((0, 2))
    valid = np.isfinite(X_raw).all(1) & have_pyiri
    any_label = np.isfinite(R).any((0, 2))
    tr = np.flatnonzero(valid & (lab == sp.TRAIN) & any_label)
    va = np.flatnonzero(valid & (lab == sp.VAL) & any_label)
    te = np.flatnonzero(valid & (lab == sp.TEST))
    for name, L in (("train", sp.TRAIN), ("val", sp.VAL), ("test", sp.TEST)):
        n_all = int((lab == L).sum())
        n_bad = int(((lab == L) & ~valid).sum())
        log(f"{name}: {n_all} hours, {n_bad} dropped for missing inputs or PyIRI")
    X, stats = standardize(X_raw, groups, tr)
    log(f"inputs {X.shape[1]}: " + ", ".join(
        f"{k} {int((groups == k).sum())}" for k in pd.unique(groups)))

    fit = np.zeros(lt.shape, bool)
    fit[tr] = True
    score = np.zeros(lt.shape, bool)
    score[te] = True
    sd = np.array([np.nanstd(R[i][fit]) for i in range(len(g.PARAMS))])
    log("D6 scale, PyIRI residual SD over train cells: "
        + ", ".join(f"{p} {s:.3f}" for p, s in zip(g.PARAMS, sd)))

    Xt = torch.from_numpy(X.astype(np.float32))
    Rt = torch.from_numpy(np.ascontiguousarray(R.transpose(1, 0, 2)).astype(np.float32))
    Ft = torch.from_numpy(fsh)
    m_idx = torch.from_numpy(((hours.year - YEARS[0]) * 12 + hours.month - 1)
                             .to_numpy().astype(np.int64))
    ut = torch.from_numpy(hours.hour.to_numpy().astype(np.int64))
    F_of = lambda r: Ft[m_idx[r], ut[r]]                            # noqa: E731
    var = torch.tensor(sd ** 2, dtype=torch.float32)

    # sanity: the untrained network is rung 0
    torch.manual_seed(0)
    c0 = correction(Net(X.shape[1], sd), Xt, F_of, te)
    log(f"check untrained network: max |correction| on test hours {np.abs(c0).max():.2e}")
    if np.abs(c0).max() > 1e-6:
        sys.exit("untrained network is not rung 0; stop")

    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 3 if args.smoke else MAX_EPOCHS
    monitor = {"train": tr} if args.smoke else {"train": tr, "test": te}
    nets, info, curves = {}, {}, {}
    for seed in seeds:
        t0 = time.time()
        net, best_ep, curve = train(seed, Xt, F_of, Rt, tr, va, var, sd, epochs, log,
                                    monitor=monitor)
        nets[seed] = net
        info[seed] = {"best_epoch": best_ep, "epochs_run": curve[-1]["epoch"],
                      "minutes": (time.time() - t0) / 60}
        curves[f"seed {seed}"] = pd.DataFrame(curve)
        curves[f"seed {seed}"].to_csv(os.path.join(args.out, f"curve_seed{seed}.csv"),
                                      index=False)
        torch.save({"state_dict": net.state_dict(), "input_stats": stats,
                    "groups": groups.tolist(), "codes": codes, "scale": sd.tolist()},
                   os.path.join(args.out, f"model_seed{seed}.pt"))
        log(f"  seed {seed}: {info[seed]['minutes']:.1f} min")
    png = os.path.join(plots, "E005_year.png")
    plot_training(curves, "E005, all drivers with 3 days of history "
                  "(F10.7, Kp, Dst, AE, day of year)\n"
                  "trained 8 years, tested on 2014 and 2019"
                  + (" (smoke)" if args.smoke else ""), png)
    log(f"wrote {png}")
    if args.smoke:
        log(f"smoke run done in {(time.time() - t_start) / 60:.1f} min; no test readout")
        return

    # readout
    units = {"foF2": "MHz", "hmF2": "km"}
    years = {"all": np.ones(hours.size, bool), "2014": hours.year == 2014,
             "2019": hours.year == 2019}
    rows, summary = [], {}
    corr = {s: correction(nets[s], Xt, F_of, te) for s in seeds}
    for i, p in enumerate(g.PARAMS):
        g1, o2, o3, fell = e4.fit_offsets(R[i], fit, lt)
        base = {k: R[i] - e4.offset(k, g1, o2, o3, lt) for k in RUNGS}
        for s in seeds:
            err_net = R[i].copy()
            err_net[te] -= corr[s][:, i, :]
            for yname, ymask in years.items():
                sc = score & ymask[:, None]
                rm, ns, bs = {}, None, {}
                for k in RUNGS:
                    rm[k], ns, bs[k] = per_station_rmse(base[k], sc)
                rm["net"], _, bs["net"] = per_station_rmse(err_net, sc)
                summary[f"seed {s} {p} {yname}"] = summarize(rm, ns, list(rm))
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
                print_block(f"seed {s} {p} {yname}", summary[f"seed {s} {p} {yname}"],
                            units[p])

    verdict = {}
    for p in g.PARAMS:
        passes, refutes = 0, 0
        for s in seeds:
            x = summary[f"seed {s} {p} all"]
            n, net, r2 = x["scored"], x["net"], x["2"]
            k = k_needed(n)
            passed = net["median"] < r2["median"] and net["beats_2"] >= k
            refuted = net["beats_2"] <= n / 2
            passes += passed
            refutes += refuted
            print(f"RULE {p} seed {s}: median {net['median']:.3f} vs rung 2 "
                  f"{r2['median']:.3f}, beats rung 2 at {net['beats_2']} of {n} "
                  f"(need {k}) -> {'pass' if passed else 'no pass'}; beats rung 3 at "
                  f"{net['beats_3']} of {n}, median vs rung 3 {x['3']['median']:.3f}; "
                  f"beats rung 1 at {net['beats_1']} of {n}")
        outcome = ("holds" if passes >= 2 else "refuted" if refutes >= 2
                   else "inconclusive")
        verdict[p] = outcome
        tag = "HYPOTHESIS" if p == "foF2" else "SECONDARY"
        print(f"{tag} {p}: {passes} of {len(seeds)} seeds pass -> {outcome}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "verdict": verdict, "training": info,
                   "scale": dict(zip(g.PARAMS, sd.tolist())),
                   "input_stats": stats}, fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json; "
        f"total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
