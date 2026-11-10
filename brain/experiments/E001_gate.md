# E001: the gate

Serves: the gate from objective.md.

Hypothesis: PyIRI's foF2 error at the 20 spread stations in 2015 stays
correlated over long distances, so a low-order coefficient correction can
represent it. Fixed before running, the e-folding length L of a fit
r(d) = a exp(-d / L) to the station pair correlations decides the outcome, with
cut points at the geometric midpoints of the objective's 3,000, 700 and 300 km:

- L of 1,450 km or more: proceed.
- L from 460 to 1,450 km: marginal, truncation order becomes the whole story.
- L under 460 km: refuted, report the measurement.

Also fixed before running:

- Labels: daily route, every record within 7.5 minutes of a whole UT hour,
  median per station-hour. foF2 outside 1 to 20 MHz and hmF2 outside 150 to 600
  km are removed and counted.
- PyIRI: `basis.predict_day` with the day's OMNI2 F10.7 (D1). Residual is
  observation minus PyIRI.
- Correlation: Pearson over common hours, pairs with at least 500. The 95%
  interval on L comes from 200 bootstrap resamples of days.
- Secondary, not deciding: the day-to-day anomaly (residual minus each station's
  month by UT-hour mean), hmF2, and quiet against storm hours (Kp of 5 or more,
  pairs with at least 50 common hours).
- Variance split: the share of PyIRI's foF2 mean squared error a per-station
  constant removes, and the share a leave-one-station-out fit at lmax 0 to 3
  removes at each hour, using only the other stations present then.
- dC(t): per-hour least squares at lmax 3 (D2) over hours with at least 16
  stations and full rank. If fewer than 500 such hours exist, fall back to lmax 2
  with at least 9 stations. Each coefficient is regressed on driver sets with
  leave-one-month-out cross-validation. Visible driver dependence means a
  cross-validated R2 of 0.1 or more for the degree 0 coefficient on all drivers.

Date and model: 2026-11-10. Claude Opus 5.5. No network trained.

Starting commit: 7a0d01d, with these changes uncommitted.

Change: decisions D1 to D9 recorded and applied to objective.md and the notes.
`basis.months_for_day`, `basis.predict_day` and `basis.verify_day_against_pyiri`
added, with a test. `fetch_ionosonde` falls back to bundled coordinates when
GIRO returns 504. New `scripts/e001_gate.py` and `scripts/e001_explore.py`.
Labels for 2015 and drivers for 2009 to 2021 fetched into `data/`. JB57N and
GA762 have no 2015 data on the NOAA mirror, so 18 stations ran, not 20.

Dev check lines:

```
day 3 foF2   max relative error 1.58e-15     (iricoeff.basis, daily blend)
foF2 max relative error 2.49e-15             (iricoeff.basis, operator)
stations 18: AS00Q CAJ2M CS31K EA036 GR13L HA419 HO54K IC437 JI91J MA155 ND61R NI63_ PA836 PE43K PSJ5J SJJ18 TV51R WP937
foF2: 142742 records kept, 1 removed by bounds (1.0, 20.0); station-hours 98751, per station min 552 median 6178 max 7651
hmF2: 96714 records kept, 361 removed by bounds (150.0, 600.0); station-hours 54665, per station min 0 median 1856 max 7339
F10.7 daily: 1 missing days, range 79.5 to 255.0
foF2 residual: n 98403, mean -0.178, std 1.574, rmse 1.584
hmF2 residual: n 54463, mean +3.349, std 34.727, rmse 34.888
storm hours (Kp >= 5): 387 of 8760
foF2 residual: 139 pairs, a 0.35, L 17,889 km (95% 14,318 to 20,000)
    mean r by distance  2-3k: +0.42 (n 8); 3-5k: +0.27 (n 10); 5-8k: +0.22 (n 29); 8-12k: +0.16 (n 36); 12-20k: +0.18 (n 56)
foF2 anomaly: 138 pairs, a 0.36, L 14,829 km (95% 11,391 to 18,598)
hmF2 residual: 46 pairs, a 0.16, L 20,000 km (95% 14,331 to 20,000)
foF2 quiet: 137 pairs, a 0.34, L 20,000 km
foF2 storm: 115 pairs, a 0.48, L 9,323 km
GATE: foF2 L = 17,889 km -> proceed
per-station constant removes 4.8% of foF2 MSE (in-sample)
leave-one-station-out SH lmax 0: removes +7.6% of foF2 MSE (96992 points); +7.1% after station constants (96992 points)
leave-one-station-out SH lmax 1: removes -23.9% of foF2 MSE (96957 points); -24.1% after station constants (96957 points)
leave-one-station-out SH lmax 2: removes -527.6% of foF2 MSE (73708 points); -512.3% after station constants (73708 points)
leave-one-station-out SH lmax 3: removes +nan% of foF2 MSE (0 points); +nan% after station constants (0 points)
lmax 3 fit: 132 hours, under 500, falling back to lmax 2
dC fit at lmax 2: 7729 hours with at least 9 stations
dC ~ solar       : CV R2 degree 0 +0.048, variance-weighted over 9 coefficients -0.001
dC ~ geomagnetic : CV R2 degree 0 -0.001, variance-weighted over 9 coefficients -0.001
dC ~ all drivers : CV R2 degree 0 +0.053, variance-weighted over 9 coefficients -0.001
dC ~ UT only     : CV R2 degree 0 +0.003, variance-weighted over 9 coefficients -0.000
driver dependence visible (degree 0 CV R2 >= 0.1): False
```

Exploratory, not pre-registered, from `scripts/e001_explore.py`:

```
closest pair km 2376 pairs 139
floor fit r = c + a exp(-d/L): c 0.17, a 0.80, L 2,084 km, sd(L) 802; implied r at 0 km 0.97
hourly mean residual over >= 8 stations: 6569 hours, std 0.73 MHz
  mean residual ~ solar       : CV R2 +0.393
  mean residual ~ geomagnetic : CV R2 -0.049
  mean residual ~ all drivers : CV R2 +0.383
  mean residual ~ UT only     : CV R2 -0.029
  mean residual, storm hours 316: -0.27 MHz; quiet -0.23 MHz
```

Decision: the gate passes by its pre-registered rule, but the rule was
ill-posed and the pass is weaker than L = 17,889 km suggests. The correlation
falls from 0.42 at 2,000 to 3,000 km to a floor near 0.17 that does not decay,
and a pure exponential can only fit that floor with a very long L. With a floor
term, L is about 2,100 km with a standard error of 800, still in the proceed
band but resting on extrapolation, since no pair is closer than 2,376 km. The
range the objective's thresholds refer to, 300 to 3,000 km, is unmeasured.

Three further findings change plans. The global mean residual depends on solar
activity, with a cross-validated R2 of 0.39, and not linearly on geomagnetic
drivers. The pre-registered dC test missed this because the per-hour lmax 2
fit is too noisy. Unregularized per-hour fits beyond lmax 0 lose skill out of
sample, so per-hour least squares is not a usable diagnostic at this station
density. PyIRI's residual spreads for D6 are 1.57 MHz in foF2 and 34.7 km in
hmF2.

Next action: E002, the short-range decorrelation. Rerun the same analysis on
stations chosen in clusters, with pairs from 100 to 2,000 km, to measure what
E001 could only extrapolate.

Not verified:

- Pairs under 2,376 km, so the shape of the correlation below that distance.
- Whether the solar dependence of the mean residual is solar or seasonal. In one
  year F10.7 and its 81-day mean drift with the season, and leave-one-month-out
  removes only part of that confound.
- Storm behaviour beyond the global mean. Storm effects change sign with
  latitude and local time, so a linear fit to a global mean can hide them.
- hmF2 at seven stations, which report none: CS31K, HA419, HO54K, ND61R, NI63_,
  PE43K and TV51R.
- Station coordinates came from pynasonde's table, since GIRO returned 504.
- `PyVALION.robust_iterative_filter` was not applied. The bounds removed 1 foF2
  and 361 hmF2 records.
- One day of 2015 has no F10.7, so PyIRI is missing for it.
