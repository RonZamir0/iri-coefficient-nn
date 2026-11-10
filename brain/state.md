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

E001 gives a first number for rung 0 outside any split: on 18 spread stations
in 2015, PyIRI's foF2 RMSE is 1.58 MHz and its hmF2 RMSE is 34.9 km.

The forward operator check passes on 2026-11-10: foF2 2.49e-15, hmF2 3.06e-15,
worst of six parameters 4.49e-15 on B1, against a limit of 1e-10. The daily
blend matches `IRI_density_1day` to 2.3e-15. All 10 tests pass.

## Last result

E001, the gate, passes by its pre-registered rule, but weakly. No station pair
was closer than 2,376 km, so the decorrelation below that is extrapolated. With
a floor term the e-folding length is about 2,100 km, with a standard error of
800. The global mean residual depends on solar activity, not linearly on
geomagnetic drivers. See `experiments/E001_gate.md`.

## Next action

E002, the short-range decorrelation. Rerun the E001 analysis on clustered
stations with pairs from 100 to 2,000 km, and fix its decision rule before
running, with a floor term in the fitted model.

After E002: pull GAMBIT's station lists over a year (D8), run the full label
pull for 2010 to 2020, and freeze the splits.

## Open questions

1. Is the mean residual's solar dependence solar or seasonal? One year cannot
   separate them. A second year at different activity can.
2. Where do storm effects show? They change sign with latitude and local time,
   so E001's global linear fit cannot see them. Per-station or per-latitude-band
   regressions on Dst and Kp would.
3. How few IRTAM-free stations is too few for the headline split (D8)?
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

Open questions 1, 2, 3 and 5 in `notes/method.md` also stand. Its question 4,
geomagnetic against solar, has a first answer in E001.
