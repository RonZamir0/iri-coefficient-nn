"""E018's source check: GIRO's getbest values against the NOAA labels on 2024.

E018 needs 2025 and 2026 labels, which only GIRO's ``fastchar/getbest``
serves (``iricoeff.fetch_giro``); every earlier label came from the NOAA
mirror. This fetches March and May 2024 (a quiet month and the storm month)
at 5 stations that have both, and compares them as records matched on time
and as the hourly labels training uses (``e001_gate.load_labels``: median
within 7.5 min of the hour, E001's bounds). GIRO is also read with
autoscaled records only (CS not 999), since "best" prefers manual scalings.

Cut points, fixed 2026-12-01 before any GIRO record was read, on the hourly
labels pooled over the 5 stations, GIRO minus NOAA:

- Same source: RMS difference at most 0.1 MHz on foF2 and 5 km on hmF2
  (in quadrature they add under 1% to E017's 1.09 MHz and 29.6 km). Then
  GIRO's labels are used as served and the mix is a stated deviation.
- Otherwise, if GIRO autoscaled-only meets both, E018 keeps CS not 999.
- Otherwise E018 keeps only stations that meet both on their own, and a
  decision record says so.

Raw GIRO files go to ``data/giro_check/`` (gitignored); the summary to
``data/e018/source_check.json`` and the log to stdout.

    PYTHONPATH=src python3 scripts/compare_giro_noaa.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
from iricoeff import fetch_giro                          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS = ("PQ052", "MHJ45", "GA762", "IC437", "EA653")
YEAR, MONTHS = 2024, (3, 5)
NOAA = os.path.join(ROOT, "data", "labels_full")
RAW = os.path.join(ROOT, "data", "giro_check")
OUT = os.path.join(ROOT, "data", "e018", "source_check.json")
CUT = {"foF2": 0.1, "hmF2": 5.0}
EXACT = {"foF2": 0.01, "hmF2": 1.0}


def hourly(df: pd.DataFrame, name: str) -> np.ndarray:
    """(param, hour of year) labels from the records of the months compared.

    Both sources are clipped to the same records first, so an hour at a
    month's edge never mixes in records only one source holds."""
    path = os.path.join(RAW, "cmp", f"{name}.parquet")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df[df.datetime.dt.month.isin(MONTHS)].to_parquet(path, index=False)
    obs = g.load_labels([path], YEAR)[0][:, :, 0]
    month = pd.date_range(f"{YEAR}-01-01", periods=obs.shape[1], freq="h").month
    obs[:, ~np.isin(month, MONTHS)] = np.nan
    return obs


def records(noaa: pd.DataFrame, giro: pd.DataFrame) -> dict:
    m = noaa.merge(giro, on="datetime", suffixes=("_noaa", "_giro"))
    out = {"noaa": len(noaa), "giro": len(giro), "matched": len(m)}
    cls = np.select([m.cs == 999, m.cs < 0], ["manual", "unknown"], "auto")
    for p in g.PARAMS:
        d = (m[f"{p}_giro"] - m[f"{p}_noaa"]).abs()
        ok = d.notna()
        out[p] = {"both": int(ok.sum()), "equal": round(float((d[ok] <= EXACT[p]).mean()), 3)}
        for c in ("manual", "auto", "unknown"):
            k = ok & (cls == c)
            if k.any():
                out[p][c] = {"n": int(k.sum()), "equal": round(float((d[k] <= EXACT[p]).mean()), 3),
                             "median_abs": round(float(d[k].median()), 3)}
    return out


def diff(a: np.ndarray, b: np.ndarray) -> dict:
    """GIRO minus NOAA, hourly, per parameter."""
    out = {}
    for i, p in enumerate(g.PARAMS):
        ok = np.isfinite(a[i]) & np.isfinite(b[i])
        d = a[i, ok] - b[i, ok]
        out[p] = {"hours": int(ok.sum()), "noaa_only": int((np.isfinite(b[i]) & ~ok).sum()),
                  "giro_only": int((np.isfinite(a[i]) & ~ok).sum())}
        if ok.any():
            out[p].update(mean=round(float(d.mean()), 3), rms=round(float(np.sqrt((d ** 2).mean())), 3),
                          exact=round(float((np.abs(d) <= EXACT[p]).mean()), 3),
                          over_cut=round(float((np.abs(d) > CUT[p]).mean()), 3))
    return out


def meets(r: dict) -> bool:
    return all(r[p].get("rms", np.inf) <= CUT[p] for p in g.PARAMS)


def main() -> None:
    pos = json.load(open(os.path.join(ROOT, "data", "positions_full.json")))
    for s in STATIONS:
        fetch_giro.fetch_year(s, YEAR, MONTHS, pos[s]["lat"], pos[s]["lon"], RAW,
                              log=lambda m: print(m, flush=True))
    result, pooled = {"stations": {}}, {k: [] for k in ("noaa", "best", "auto")}
    for s in STATIONS:
        gp = os.path.join(RAW, f"{s}_{YEAR}.parquet")
        if not os.path.exists(gp):
            print(f"{s}: no GIRO file, skipped")
            continue
        giro = pd.read_parquet(gp)
        giro = giro[giro.datetime.dt.month.isin(MONTHS)]
        noaa = pd.read_parquet(os.path.join(NOAA, f"{s}_{YEAR}.parquet"))
        noaa = noaa[noaa.datetime.dt.month.isin(MONTHS)]
        h = {"noaa": hourly(noaa, f"{s}_noaa"), "best": hourly(giro, f"{s}_best"),
             "auto": hourly(giro[giro.cs != 999], f"{s}_auto")}
        for k in pooled:
            pooled[k].append(h[k])
        r = {"cs": giro.cs.map(lambda c: "manual" if c == 999 else "unknown" if c < 0
                               else "auto").value_counts().to_dict(),
             "records": records(noaa, giro),
             "hourly_best": diff(h["best"], h["noaa"]), "hourly_auto": diff(h["auto"], h["noaa"])}
        r["meets_best"], r["meets_auto"] = meets(r["hourly_best"]), meets(r["hourly_auto"])
        result["stations"][s] = r
        print(s, json.dumps(r), flush=True)
    if not result["stations"]:
        raise SystemExit("no GIRO data fetched; nothing compared")
    cat = {k: np.concatenate(v, 1) for k, v in pooled.items()}
    result["pooled_best"] = diff(cat["best"], cat["noaa"])
    result["pooled_auto"] = diff(cat["auto"], cat["noaa"])
    if meets(result["pooled_best"]):
        verdict = "same source: use GIRO as served, a stated deviation"
    elif meets(result["pooled_auto"]):
        verdict = "keep GIRO autoscaled only (CS not 999)"
    else:
        keep = [s for s, r in result["stations"].items() if r["meets_best"]]
        verdict = f"keep only stations that meet the cut: {keep}; needs a decision record"
    result["verdict"] = verdict
    result["stations_compared"] = len(result["stations"])
    for k in ("pooled_best", "pooled_auto"):
        print(k, json.dumps(result[k]))
    print("VERDICT", verdict)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
