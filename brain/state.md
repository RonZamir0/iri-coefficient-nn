# State

Updated 2026-11-11.

## Baseline

No baseline has been measured on frozen splits, and no network has been
trained. These are the baselines from `objective.md`, in order:

| Rung | Baseline | Result |
|---|---|---|
| 0 | PyIRI as shipped | not measured on splits |
| 1 | global constant offset | not measured |
| 2 | per-station constant bias, the bar on year and storm splits | not measured |
| 3 | per-station and local-time bias | not measured |
| 4 | IRTAM | not measured |

E002 gives a first number for rung 0 outside any split: on 46 usable stations
in 2015, PyIRI's foF2 RMSE is 1.34 MHz and its hmF2 RMSE is 32.3 km.

The forward operator check passes on 2026-11-10: foF2 2.49e-15, hmF2 3.06e-15,
worst of six parameters 4.49e-15 on B1, against a limit of 1e-10. The daily
blend matches `IRI_density_1day` to 2.3e-15. All 14 tests pass.

## Last result

E003: only 8 of the 49 usable stations are absent from every GAMBIT list in
2015, against a pre-registered threshold of 10, so the D8 fallback applies. The
main station result is leave-station-out over 5 folds; the IRTAM comparison is
secondary. See `experiments/E003_irtam_free.md`.

Before that, the gate passed on direct measurement (E002). PyIRI's foF2 error
correlates 0.89 between stations 20 to 250 km apart, falls to 0.67 at 1,000 to
2,000 km and settles near 0.21. The e-folding length is 1,936 km. hmF2 is less
coherent, 0.5 to 0.7 at short range. See `experiments/E002_short_range.md`.

Data in hand: labels for all 49 usable stations, 2010 to 2020, 479
station-years, 255 MB, after a catch-up pass that found nothing new. GAMBIT
lists for 2015, 702 files. Splits are frozen in `splits/v1.json`:

- Year: train 69,720 h, val 8,760, test 17,520, gap 432.
- Storm: 26 storms, 13 train, 5 val, 8 test; val 485 h, test 776 h.
- Station: headline test empty (D8 fallback), val 5 sites (AS00Q, JI91J,
  MA155 with MO155, PA836, TV51R), train 43; 5 folds of 10, 11, 9, 10, 9.
  Co-located instruments are kept together (D10 addendum).

## Next action

Commit E003 and the splits. Then the baseline ladder, rungs 0 to 3, on all three
frozen splits, each scored per station as well as pooled, since coverage is
7.6x uneven. Pre-register it as E004 first: metrics, which split each rung is
scored on, and the outlier filter (foF2 = 110 MHz, hmF2 < 150 km). Rung 4,
IRTAM, needs IRTAM coefficients beyond 2015 and comes later.

## Open questions

1. Is the mean residual's solar dependence solar or seasonal? One year cannot
   separate them. A second year at different activity can.
2. Where do storm effects show? They change sign with latitude and local time,
   so E001's global linear fit cannot see them. Per-station or per-latitude-band
   regressions on Dst and Kp would.
3. The storm split is thin: 485 validation hours from 5 storms. Early stopping
   on it may be noisy; the year split's validation set may serve better.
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
