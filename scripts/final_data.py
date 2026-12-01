"""The final dataset of D17 and D18: labels, PyIRI as shipped and the basis on splits/v4.json.

load() returns the admitted stations of splits/v4.json in alphabetical order
with their positions, and on the hourly grid 2010 to 2024: obs and pyiri
(param, hour, station) float32, and fsh (month, UT, station, mode) float32
with month index (year - 2010) * 12 + month - 1. The first call builds them
with E005's loader (E004's data unit, bounds and PyIRI as shipped), which
takes several minutes, and caches them under data/final/. Later calls read
the cache. The cache is rebuilt if the stations, the label files or the
drivers file change.

The test years are locked by D17. load(lock_test=True) blanks every label in
a test year or a test-labelled hour, which every script but the final
scorecard must ask for. Before that, D19's screen blanks whole station-years
whose daytime foF2 is not physical; load logs each one it drops.

    PYTHONPATH=src python3 scripts/final_data.py      # build the cache, print a summary
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g                                    # noqa: E402
import e005_first_network as e5                          # noqa: E402
import e007_driver_window as e7                          # noqa: E402
from iricoeff import splits as sp                        # noqa: E402

SPLITS = "splits/v4.json"
LABELS = "data/labels_full"
DRIVERS = "data/drivers_full.parquet"
CACHE = "data/final"
WINDOW_DAYS = 1                  # D12
SCREEN_MHZ, SCREEN_SHARE, SCREEN_MIN_HOURS = 2.0, 0.20, 50     # D19


def stations(spec: dict):
    st = spec["station"]["stations"]
    codes = sorted(c for c, s in st.items() if s["admitted"])
    return (codes, np.array([st[c]["lat"] for c in codes]),
            np.array([st[c]["lon"] for c in codes]))


def screen(hours, obs, lon):
    """D19: (station index, year, share) for each station-year with more than
    SCREEN_SHARE of its daytime (10 to 14 LT) foF2 hours below SCREEN_MHZ."""
    lt = (hours.hour.to_numpy()[:, None] + lon[None, :] / 15.0) % 24
    day = (lt >= 10) & (lt <= 14)
    out = []
    for y in np.unique(hours.year):
        rows = hours.year == y
        f, d = obs[0][rows], day[rows]
        have = d & np.isfinite(f)
        n = have.sum(0)
        low = (have & (np.nan_to_num(f, nan=99.0) < SCREEN_MHZ)).sum(0)
        for c in np.flatnonzero((n >= SCREEN_MIN_HOURS) & (low > SCREEN_SHARE * n)):
            out.append((int(c), int(y), float(low[c] / n[c])))
    return out


def _key(codes, labels, drivers, years) -> str:
    h = hashlib.sha256(json.dumps([codes, list(years)]).encode())
    for f in sorted(os.listdir(labels)):
        if f.endswith(".parquet") and f[:-8].rsplit("_", 1)[0] in codes:
            h.update(f"{f} {os.path.getsize(os.path.join(labels, f))}".encode())
    h.update(f"{os.path.getsize(drivers)} {os.path.getmtime(drivers)}".encode())
    return h.hexdigest()[:16]


def load(splits=SPLITS, labels=LABELS, drivers=DRIVERS, cache=CACHE,
         lock_test: bool = True, log=print):
    """hours, obs, pyiri, fsh, codes, lat, lon, spec; see the module docstring."""
    spec = sp.load(splits)
    codes, lat, lon = stations(spec)
    years = range(spec["years"][0], spec["years"][1] + 1)
    key = _key(codes, labels, drivers, years)
    path = os.path.join(cache, key)
    if not os.path.exists(os.path.join(path, "fsh.npy")):
        t0 = time.time()
        log(f"building the final-data cache {path} ({len(codes)} stations, "
            f"{years[0]} to {years[-1]})")
        hours, obs, pyiri, fsh = e5.load_all_with_basis(labels, codes, lat, lon,
                                                        drivers, years=years)
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "obs.npy"), obs.astype(np.float32))
        np.save(os.path.join(path, "pyiri.npy"), pyiri.astype(np.float32))
        np.save(os.path.join(path, "fsh.npy"), fsh)
        with open(os.path.join(path, "manifest.json"), "w") as fh:
            json.dump({"splits": splits, "labels": labels, "drivers": drivers,
                       "codes": codes, "years": [years[0], years[-1]]}, fh, indent=1)
        log(f"built in {(time.time() - t0) / 60:.1f} min")
    hours = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    obs = np.load(os.path.join(path, "obs.npy"))
    pyiri = np.load(os.path.join(path, "pyiri.npy"))
    fsh = np.load(os.path.join(path, "fsh.npy"), mmap_mode="r")
    for c, y, share in screen(hours, obs, lon):
        obs[:, hours.year == y, c] = np.nan
        log(f"D19 screen: dropped {codes[c]} {y}, daytime foF2 below "
            f"{SCREEN_MHZ:g} MHz in {share:.0%} of hours")
    if lock_test:
        lab = sp.time_labels(spec, "year", hours).to_numpy()
        locked = hours.year.isin(spec["year"][sp.TEST]) | (lab == sp.TEST)
        obs[:, locked] = np.nan
        assert not np.isfinite(obs[:, locked]).any()
    return hours, obs, pyiri, fsh, codes, lat, lon, spec


def inputs(hours: pd.DatetimeIndex, drivers=DRIVERS):
    """D12's 61 causal inputs per hour, unstandardized, and their groups."""
    X, groups = e5.driver_features(drivers, hours)
    cols = e7.arm_columns(groups, e7.window(WINDOW_DAYS))
    return X[:, cols], groups[cols]


def main() -> None:
    hours, obs, pyiri, fsh, codes, lat, lon, spec = load()
    X, groups = inputs(hours)
    for i, p in enumerate(g.PARAMS):
        have = np.isfinite(obs[i] - pyiri[i]).sum(0)
        print(f"{p}: station-hours outside the test years {int(have.sum())}, "
              f"per station min {have.min()} median {int(np.median(have))}")
    print(f"stations {len(codes)}, hours {hours.size}, hours without PyIRI "
          f"{int((~np.isfinite(pyiri).all((0, 2))).sum())}, hours with a missing input "
          f"{int((~np.isfinite(X).all(1)).sum())}, inputs {X.shape[1]}, "
          f"fsh {fsh.shape}")


if __name__ == "__main__":
    main()
