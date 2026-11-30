"""Draft, unnumbered: latitude regime against distance in E010's transfer. Exploratory.

Reads E010's per-station table and trains nothing. Each station's held-out
foF2 share (median of 3 seeds) is set against its distance to the nearest
training station, with stations banded by quasi-dipole latitude: low below
20 degrees, high 60 or more, mid between. H1: within mid latitudes the share
falls with distance (Spearman). H2: high-latitude stations fall below the
95% prediction interval of the mid-latitude line g = a + b d. The protocol is
in brain/experiments/draft_latitude_regime.md; this script implements that and
nothing else.

    PYTHONPATH=src python3 scripts/draft_latitude_regime.py --out data/eNNN
    PYTHONPATH=src python3 scripts/draft_latitude_regime.py --smoke --out <scratch>

--smoke runs the sanity checks and prints the bands, then stops before any
gain statistic.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import PyIRI.sh_library as shl
from scipy.stats import spearmanr
from scipy.stats import t as student_t

PARAMS = ("foF2", "hmF2")
CLASSES = ("all", "G1")
MIN_N = 100
LOW_QD, HIGH_QD = 20.0, 60.0
QD_EPOCHS = (2014, 2019)
BOUNDARY_DEG = 2.0
PI = 0.95
N_BOOT = 2000
E010_SCORED = {("foF2", "all"): 49, ("hmF2", "all"): 47,
               ("foF2", "G1"): 48, ("hmF2", "G1"): 44}
# D: eastern Australia and New Zealand, a fixed box, described without a rule
AUS_BOX = {"lat": (-50.0, -10.0), "lon": (140.0, 180.0)}


def qd_lat(lat, lon):
    """Quasi-dipole latitude by PyIRI's Apex, averaged over QD_EPOCHS."""
    q = [shl.Apex(lat, lon, pd.Timestamp(y, 1, 1), "GEO_2_MLT")[0] for y in QD_EPOCHS]
    return np.mean(q, axis=0), float(np.abs(q[0] - q[-1]).max())


def band_of(qd):
    a = np.abs(qd)
    return np.where(a < LOW_QD, "low", np.where(a >= HIGH_QD, "high", "mid"))


def gains(df, p, cname):
    """Per station: share removed by the held-out (LSO) and seen (S) networks,
    each seed and the median of seeds, for stations scored as in E010."""
    d = df[(df.param == p) & (df["class"] == cname) & (df.years == "all")
           & (df.n >= MIN_N)]
    t = d.pivot_table(index=["station", "seed"], columns="model", values="rmse")
    g = (1 - (t["LSO"] / t["0"]) ** 2).unstack("seed")
    g.columns = [f"g_seed{s}" for s in g.columns]
    g["g"] = g.median(axis=1)
    g["g_seen"] = (1 - (t["S"] / t["0"]) ** 2).groupby("station").median()
    return g


def line_fit(x, y):
    """Least squares y = a + b x, with a function for the prediction interval."""
    n = x.size
    b, a = np.polyfit(x, y, 1)
    s = np.sqrt(((y - a - b * x) ** 2).sum() / (n - 2))
    sxx = ((x - x.mean()) ** 2).sum()
    q = student_t.ppf(0.5 + PI / 2, n - 2)

    def interval(x0):
        half = q * s * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / sxx)
        return a + b * x0 - half, a + b * x0 + half
    return a, b, interval


def place(gv, lo, hi):
    return "below" if gv < lo else "above" if gv > hi else "inside"


def band_verdict(places):
    n = len(places)
    below = sum(p == "below" for p in places)
    if below > n / 2:
        return "below the distance trend"
    if n - below > n / 2:
        return "consistent with distance"
    return "mixed"


def analyse(t, col, log, tag):
    """A (Spearman within mid) and B (prediction interval) on column col."""
    mid = t[t.band == "mid"]
    rho, pval = spearmanr(mid.d, mid[col])
    a, b, interval = line_fit(mid.d.to_numpy() / 1000, mid[col].to_numpy())
    out = {"A": {"n_mid": int(len(mid)), "spearman": float(rho), "p": float(pval),
                 "holds": bool(rho < 0 and pval < 0.05)},
           "B": {"a": float(a), "b_per_1000km": float(b), "bands": {}}}
    log(f"{tag} A: mid-latitude stations {len(mid)}, Spearman of share with distance "
        f"{rho:+.3f} (p {pval:.4f}) -> {'holds' if out['A']['holds'] else 'not shown'}")
    log(f"{tag} B: mid-latitude line share = {a:+.3f} {b:+.3f} per 1000 km; "
        f"{PI:.0%} prediction interval for a new station")
    for band in ("high", "low"):
        rows = []
        for c, r in t[t.band == band].iterrows():
            lo, hi = interval(r.d / 1000)
            rows.append({"station": c, "d": float(r.d), "qd": float(r.qd),
                         "g": float(r[col]), "lo": float(lo), "hi": float(hi),
                         "place": place(r[col], lo, hi)})
        verdict = band_verdict([x["place"] for x in rows])
        out["B"]["bands"][band] = {"stations": rows, "verdict": verdict}
        log(f"{tag} B {band}: " + "; ".join(
            f"{x['station']} d {x['d']:.0f} km share {x['g']:+.3f} vs "
            f"[{x['lo']:+.3f}, {x['hi']:+.3f}] {x['place']}" for x in rows)
            + f" -> {verdict}")
    return out


def bootstrap_bands(t, col, rng):
    """C: least squares share = a + b d + c_low + c_high, station bootstrap."""
    def fit(s):
        X = np.c_[np.ones(len(s)), s.d / 1000, s.band == "low", s.band == "high"]
        return np.linalg.lstsq(X.astype(float), s[col].to_numpy(), rcond=None)[0]
    est = fit(t)
    draws, dropped = [], 0
    for _ in range(N_BOOT):
        s = t.iloc[rng.integers(0, len(t), len(t))]
        if not {"low", "mid", "high"} <= set(s.band):
            dropped += 1
            continue
        draws.append(fit(s))
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    names = ("intercept", "per_1000km", "low", "high")
    return {n: {"est": float(e), "lo": float(a), "hi": float(b)}
            for n, e, a, b in zip(names, est, lo, hi)} | {"dropped": dropped}


def describe_box(df, t, p, box, log):
    """D: the box's stations against the other mid-latitude ones, no rule.
    PyIRI's own RMSE is listed, since a station where PyIRI is already good
    leaves less error to remove."""
    d = df[(df.param == p) & (df["class"] == "all") & (df.years == "all")
           & (df.model == "0") & (df.n >= MIN_N)]
    rmse0 = d.groupby("station").rmse.first()
    fold = d.groupby("station").fold.first()
    rows = [{"station": c, "fold": int(fold[c]), "qd": float(t.qd[c]),
             "d": float(t.d[c]), "rmse_pyiri": float(rmse0[c]), "g": float(t.g[c]),
             "g_seen": float(t.g_seen[c])} for c in t.index if c in box]
    others = t[(t.band == "mid") & ~t.index.isin(box)]
    ref = {"n": int(len(others)), "median_g": float(others.g.median()),
           "median_g_seen": float(others.g_seen.median()),
           "median_rmse_pyiri": float(rmse0[others.index].median())}
    log(f"{p} D, eastern Australia and New Zealand: " + "; ".join(
        f"{x['station']} fold {x['fold']}, {x['d']:.0f} km, PyIRI {x['rmse_pyiri']:.3f}, "
        f"share {x['g']:+.3f}, seen {x['g_seen']:+.3f}" for x in rows)
        + f". Other mid-latitude stations ({ref['n']}): median PyIRI "
        f"{ref['median_rmse_pyiri']:.3f}, share {ref['median_g']:+.3f}, seen "
        f"{ref['median_g_seen']:+.3f}")
    return {"stations": rows, "other_mid": ref}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e010", default="data/e010")
    ap.add_argument("--stations", default="data/stations.json")
    ap.add_argument("--out", required=True, help="data/eNNN, the number it runs under")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = lambda s: print(s, flush=True)                            # noqa: E731

    df = pd.read_csv(os.path.join(args.e010, "per_station.csv"))
    near = json.load(open(os.path.join(args.e010, "summary.json")))["nearest_train_km"]
    inv = {s["ursi"]: s for s in json.load(open(args.stations))}
    codes = sorted(df.station.unique())
    lat = np.array([inv[c]["lat"] for c in codes])
    lon = np.array([inv[c]["lon"] for c in codes])
    qd, drift = qd_lat(lat, lon)
    st = pd.DataFrame({"qd": qd, "band": band_of(qd),
                       "d": df.groupby("station").nearest_train_km.first().reindex(codes)},
                      index=codes)

    ok = True
    seeds = sorted(int(x) for x in df.seed.unique())
    match = len(codes) == 49 and seeds == [0, 1, 2]
    ok &= match
    log(f"check E010 table: {len(codes)} stations, seeds {seeds} -> "
        f"{'match' if match else 'MISMATCH'}")
    diff = max(abs(st.d[c] - near[c]) for c in codes)
    ok &= diff < 1.0
    log(f"check distances against E010 summary: max |difference| {diff:.3f} km -> "
        f"{'match' if diff < 1.0 else 'MISMATCH'}")
    for (p, cname), want in E010_SCORED.items():
        n = len(gains(df, p, cname))
        ok &= n == want
        log(f"check scored stations {p} {cname}: {n} against E010's {want} -> "
            f"{'match' if n == want else 'MISMATCH'}")
    log(f"QD epochs {QD_EPOCHS}: max drift {drift:.2f} degrees")
    log("bands: " + ", ".join(f"{b} {int((st.band == b).sum())}"
                              for b in ("mid", "low", "high")))
    for b in ("low", "high"):
        log(f"  {b}: " + ", ".join(f"{c} QD {st.qd[c]:+.1f}, {st.d[c]:.0f} km"
                                   for c in st.index[st.band == b]))
    edge = [c for c in codes if min(abs(abs(st.qd[c]) - LOW_QD),
                                    abs(abs(st.qd[c]) - HIGH_QD)) < BOUNDARY_DEG]
    log(f"within {BOUNDARY_DEG:.0f} degrees of a boundary: "
        + ", ".join(f"{c} QD {st.qd[c]:+.1f} ({st.band[c]})" for c in edge))
    aus = [c for c in codes if AUS_BOX["lat"][0] <= inv[c]["lat"] <= AUS_BOX["lat"][1]
           and AUS_BOX["lon"][0] <= inv[c]["lon"] <= AUS_BOX["lon"][1]]
    log(f"eastern Australia and New Zealand box: {', '.join(aus)}")
    if not ok:
        sys.exit("sanity check failed; stop and find out why")
    if args.smoke:
        log("SMOKE: checks only, no gain statistic computed")
        return

    rng = np.random.default_rng(0)
    summary, rows = {}, []
    for p in PARAMS:
        for cname in CLASSES:
            t = gains(df, p, cname).join(st, how="inner")
            key = f"{p} {cname}"
            res = {"median": analyse(t, "g", log, f"{key} held-out"),
                   "seen": analyse(t, "g_seen", log, f"{key} seen")}
            for s in seeds:
                res[f"seed {s}"] = analyse(t, f"g_seed{s}", lambda _: None, "")
                a = res[f"seed {s}"]
                log(f"{key} seed {s}: A Spearman {a['A']['spearman']:+.3f} "
                    f"(p {a['A']['p']:.4f}); B high "
                    f"{a['B']['bands']['high']['verdict']}, low "
                    f"{a['B']['bands']['low']['verdict']}")
            res["C"] = bootstrap_bands(t, "g", rng)
            c = res["C"]
            log(f"{key} C: share = {c['intercept']['est']:+.3f} "
                + ", ".join(f"{n} {c[n]['est']:+.3f} [{c[n]['lo']:+.3f}, {c[n]['hi']:+.3f}]"
                            for n in ("per_1000km", "low", "high"))
                + f"; {c['dropped']} of {N_BOOT} resamples dropped for a missing band")
            if cname == "all":
                res["D"] = describe_box(df, t, p, aus, log)
            summary[key] = res
            for code, r in t.iterrows():
                rows.append({"param": p, "class": cname, "station": code} | r.to_dict())
            if (p, cname) == ("foF2", "all"):
                m = res["median"]
                log(f"RULE H1 foF2: Spearman {m['A']['spearman']:+.3f} (p {m['A']['p']:.4f}) "
                    f"-> {'holds' if m['A']['holds'] else 'refuted'}")
                log(f"RULE H2 foF2: high band {m['B']['bands']['high']['verdict']}; "
                    f"low band {m['B']['bands']['low']['verdict']} (reported)")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_station.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"summary": summary, "qd_drift_deg": drift,
                   "bands": st.band.to_dict(), "qd": st.qd.round(3).to_dict()},
                  fh, indent=1, default=str)
    log(f"wrote {args.out}/per_station.csv and summary.json")


if __name__ == "__main__":
    main()
