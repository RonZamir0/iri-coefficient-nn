# State

Updated 2026-11-11 16:22 MST.

## Baseline

No network has been trained. E004 measured rungs 0 to 3 on the frozen splits;
these are medians of per-station RMSE, foF2 then hmF2. The bar for each split is
marked.

| Rung | Year test | Storm test | Station folds |
|---|---|---|---|
| 0 PyIRI as shipped | 1.094 MHz, 30.6 km | 1.499, 40.2 | 1.049, 30.8 (bar) |
| 1 global offset | 1.104, 31.6 | 1.441, 39.5 | 1.027, 31.1 |
| 2 per-station offset | 1.060, 30.1 (bar) | 1.480, 39.8 (bar) | not fittable |
| 3 per station and local time | 1.022, 28.2 | 1.444, 39.0 | not fittable |
| 4 IRTAM | not measured | not measured | not measured |

The forward operator check passes on 2026-11-11: foF2 2.49e-15, worst of six
parameters 4.49e-15 on B1, against a limit of 1e-10. The daily blend matches
`IRI_density_1day` to 2.3e-15. All 14 tests pass.

## Last result

E004: fixed offsets explain little of PyIRI's error. Even rung 3, an offset per
station and local-time hour, removes 12.7% of foF2 MSE and 7.9% of hmF2 MSE at
the median station on the year test. On storms a station's own offset does worse
than the global one, and every rung's median sits inside rung 0's interval from
8 test storms. See `experiments/E004_baselines.md`.

E003 triggered the D8 fallback: 8 IRTAM-free stations against a threshold of 10,
so the main station result is leave-station-out over 5 folds. E002 measured
PyIRI's foF2 error decorrelating with an e-folding length of 1,936 km.

Data: labels for all 49 usable stations, 2010 to 2020, 479 station-years,
255 MB. GAMBIT lists for 2015. Splits frozen in `splits/v1.json`: year test 2014
and 2019, val 2017; 26 storms, 8 test and 5 val; 5 station folds, co-located
instruments kept together (D10 addendum).

## Next action

The first network, objective E1 variant D: `PyIRI + basis @ NN(drivers)` on the
station folds, scored against rung 0 per station and as a transfer curve from
E004's `nearest_train_km`. Pre-register it first: architecture and size, lmax,
driver history, loss scaling (D6), early stopping, and the decision rule.

## Open questions

1. Is the mean residual's solar dependence solar or seasonal? One year cannot
   separate them; the 2010 to 2020 labels now can.
2. Where do storm effects show? They change sign with latitude and local time,
   so E001's global linear fit cannot see them. Per-station or per-latitude-band
   regressions on Dst and Kp would.
3. The storm split is thin: 485 validation hours from 5 storms, and E004's
   storm intervals overlap across all rungs. Early stopping on it may be noisy.
   Why a station's own offset does worse than the global one during storms is
   also open.
4. Where can coordinates for the 45 unplaced stations come from? GIRO's list was
   reachable on 2026-11-02 and placed none of them, so re-running the inventory
   will not help.
5. What does the literature still change? The Vesnin 2014 thesis has a section
   on the spatial limit of assimilative maps, which bears on E002, but its host
   refused the connection. A 2020 JASTP paper, "Improving the ionospheric model
   accuracy using artificial neural network", is reported in search results to
   map IRI spherical-harmonic coefficients to GIM coefficients. Its full text
   returned 403. A summary pass over the 2026 deep learning review found no work
   on transfer to held-out stations.
6. Which truncation? A decorrelation length near 1,900 km falls between lmax 8,
   which resolves about 2,200 km, and lmax 13, about 1,400 km.
7. Does short-range coherence hold at low latitudes? E002 has only 2 low-latitude
   pairs under 1,000 km.

Open questions 1, 2, 3 and 5 in `notes/method.md` also stand. Its question 4,
geomagnetic against solar, has a first answer in E001.
