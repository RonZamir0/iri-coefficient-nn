# State

Updated 2026-11-10.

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
blend matches `IRI_density_1day` to 2.3e-15. All 10 tests pass.

## Last result

The gate passes on direct measurement (E002). PyIRI's foF2 error correlates 0.89
between stations 20 to 250 km apart, close to the 0.81 to 0.96 of two
instruments at one site, falls to 0.67 at 1,000 to 2,000 km, and settles near
0.21. The e-folding length is 1,936 km (95% 1,830 to 2,049, too narrow since
stations are not resampled). hmF2 is less coherent, 0.5 to 0.7 at short range.
The short-range evidence is mid-latitude and mostly European. E001 found that
the global mean residual depends on solar activity, not linearly on geomagnetic
drivers. See `experiments/E001_gate.md` and `experiments/E002_short_range.md`.

## Next action

In progress, paused 2026-11-11: E003 and the D10 splits. Both pulls stopped
cleanly and resume where they left off, since finished files are skipped.

1. Resume the GAMBIT pull, 120 of 702 files done (to 2015-03-03), several hours:
   `PYTHONPATH=src python3 -m iricoeff.fetch_irtam --start 2015-01-01 --end
   2015-12-31 --cadence 1500 --chars foF2 hmF2 --out data/irtam_2015`
2. Resume the label pull, 7 of 49 stations done (AS00Q to CAJ2M), most of a day:
   `sh scripts/fetch_labels.sh 2010-2020`. Run both in the background; they hit
   different hosts.
3. When GAMBIT finishes: `PYTHONPATH=src python3 scripts/e003_irtam_free.py`,
   then fill in `experiments/E003_irtam_free.md`. Its rule is already fixed.
4. When both finish: rerun `sh scripts/fetch_labels.sh` once to catch stations
   that exhausted their retries, then `PYTHONPATH=src python3
   scripts/make_splits.py` to freeze `splits/v1.json` (D10).

After that: the baseline ladder on the frozen splits.

## Open questions

1. Is the mean residual's solar dependence solar or seasonal? One year cannot
   separate them. A second year at different activity can.
2. Where do storm effects show? They change sign with latitude and local time,
   so E001's global linear fit cannot see them. Per-station or per-latitude-band
   regressions on Dst and Kp would.
3. Do D10's judgment calls hold up: test years 2014 and 2019, validation 2017,
   every third storm as test, 5 validation stations? Review before freezing.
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
