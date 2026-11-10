"""E001 exploratory checks, run after the pre-registered analysis.

Not part of the protocol in brain/experiments/E001_gate.md: a correlation fit
with a constant floor, and the hourly mean residual over stations (lmax 0)
regressed on driver sets.

    PYTHONPATH=src python3 scripts/e001_explore.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e001_gate as g

p = pd.read_csv("data/e001/pairs_foF2.csv"); p = p[(p.hours >= 500) & p.r_resid.notna()]
print("closest pair km", round(p.km.min()), "pairs", len(p))
f = lambda d, c, a, L: c + a * np.exp(-d / L)
(c, a, L), cov = curve_fit(f, p.km, p.r_resid, p0=(0.15, 0.5, 2000), bounds=([-1, 0, 10], [1, 1, 2e4]))
print(f"floor fit r = c + a exp(-d/L): c {c:.2f}, a {a:.2f}, L {L:,.0f} km, sd(L) {np.sqrt(cov[2,2]):,.0f}; implied r at 0 km {c+a:.2f}")

paths = sorted(glob.glob("data/labels/*_2015.parquet"))
obs, codes, lat, lon, *_ = g.load_labels(paths, 2015)
drv = pd.read_parquet("data/drivers.parquet").set_index("datetime").reindex(pd.date_range("2015-01-01", periods=8760, freq="h"))
f107 = drv.f107.values.reshape(-1, 24)[:, 0]
pyiri, fsh, mod = g.pyiri_shipped(2015, lat, lon, f107)
R = obs[0] - pyiri[0]
n = np.isfinite(R).sum(1); keep = n >= 8
m = np.nanmean(R[keep], 1)                     # lmax 0: mean residual over stations present
months = np.repeat([mm for _, mm in mod], 24)[keep]
d = drv[keep]
ut = np.flatnonzero(keep) % 24
harm = np.column_stack([fn(2*np.pi*k*ut/24) for k in (1, 2) for fn in (np.sin, np.cos)])
sets = {"solar": ["f107", "f107_81"], "geomagnetic": ["kp", "dst", "ae"], "all drivers": ["f107", "f107_81", "kp", "dst", "ae"]}
ok = np.isfinite(d[sets["all drivers"]].values).all(1) & np.isfinite(m)
print(f"hourly mean residual over >= 8 stations: {ok.sum()} hours, std {m[ok].std():.2f} MHz")
for name, cols in sets.items():
    print(f"  mean residual ~ {name:12s}: CV R2 {g.cv_r2(d[cols].values[ok], m[ok], months[ok]):+.3f}")
print(f"  mean residual ~ UT only     : CV R2 {g.cv_r2(harm[ok], m[ok], months[ok]):+.3f}")
st = d.kp.values[ok] >= 5
print(f"  mean residual, storm hours {st.sum()}: {m[ok][st].mean():+.2f} MHz; quiet {m[ok][~st].mean():+.2f} MHz")
dst = d.dst.values[ok]
print(f"  corr(mean residual, Dst) {np.corrcoef(m[ok], dst)[0,1]:+.2f}; corr with Kp {np.corrcoef(m[ok], d.kp.values[ok])[0,1]:+.2f}")
