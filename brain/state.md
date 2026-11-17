# State

Updated 2026-11-17 11:35 MST.

## Baseline

E004 measured rungs 0 to 3 on the frozen splits, and E005 trained the first
network on the year split. These are medians of per-station RMSE, foF2 then
hmF2; the network line is the median seed of 3. The bar for each split is
marked.

| Rung | Year test | Storm test | Station folds |
|---|---|---|---|
| 0 PyIRI as shipped | 1.094 MHz, 30.6 km | 1.499, 40.2 | 1.049, 30.8 (bar) |
| 1 global offset | 1.104, 31.6 | 1.441, 39.5 | 1.027, 31.1 |
| 2 per-station offset | 1.060, 30.1 (bar) | 1.480, 39.8 (bar) | not fittable |
| 3 per station and local time | 1.022, 28.2 | 1.444, 39.0 | not fittable |
| 4 IRTAM | not measured | not measured | not measured |
| E005 network, variant D | 0.851, 27.281 | not read out | not measured |

The forward operator check passes on 2026-11-16: foF2 3.32e-15, worst of six
parameters 4.20e-15 on B1, against a limit of 1e-10. The daily blend matches
`IRI_density_1day` to 3.2e-15. All 14 tests pass.

## Last result

E007, run 2026-11-17: driver history adds skill, 3 of 3 seeds. The 3-day
window beats the latest values alone at 41, 47 and 46 of 49 stations on foF2.
The latest values keep 75% of the 3-day gain (R_0 0.746) and still beat rung
3 at 43 stations. The first day of history brings almost all of the rest:
1 day beats latest at 44 or 45 stations, and 1, 2 and 3 days remove 0.35 to
0.39 of PyIRI's foF2 MSE. Days 2 and 3 add little and not consistently.
Validation losses tie 2 and 3 days. The user then decided D12: from E008
on, networks use the 1-day window, 61 inputs. See
`experiments/E007_driver_window.md`.

E006, run 2026-11-17: E005's gain is mostly driver skill, with a smaller,
significant seasonal term. Without day-of-year the network keeps R_D = 0.840
of the full network's foF2 MSE reduction (cut 0.8, so the hypothesis holds,
narrowly; one seed gave 0.743). Day-of-year alone keeps 0.30. Drivers alone
still beat rung 2 at 48 of 49 stations and rung 3 at 47 or 48. Adding
day-of-year beats drivers alone at 37, 47 and 44 of 49 stations. In 2014, the
high-flux year, the driver share drops, to 0.45 on hmF2. Arm F reproduced
E005's medians exactly. See `experiments/E006_season_drivers.md`.

E005, run 2026-11-17: the hypothesis holds, 3 of 3 seeds. On foF2 the network
beats rung 2 at 47, 48 and 48 of 49 stations, median 0.839 to 0.852 MHz
against 1.060. It removes 37% to 39% of PyIRI's foF2 MSE at the median station,
where rung 3 removes 13%, and it beats rung 3 at 46 to 48 stations. hmF2 holds
too, at 43 or 44 of 47. It holds in each test year, including 2014, whose
solar flux is above every training year. Only GA762 Gakona loses on foF2.
Every test station also trained in other years, so this is not transfer. See
`experiments/E005_first_network.md` and its figure.

E004: fixed offsets explain little of PyIRI's error. Even rung 3, an offset per
station and local-time hour, removes 12.7% of foF2 MSE and 7.9% of hmF2 MSE at
the median station on the year test. On storms a station's own offset does worse
than the global one, and every rung's median sits inside rung 0's interval from
8 test storms. See `experiments/E004_baselines.md`.

Sessions of 2026-11-16 and early 17. Decided D11: the model is a
nowcast with near-real-time inputs only, and forecasting is out of scope, after
a subagent review of real-time sources (latencies and sources are summarized in
D11). Pre-registered and froze E005 on the year split, and wrote and
smoke-tested its script. The crossed station design moved to E006, then to
E007 and E008 as the season ablation and the window sweep took those
numbers.

E003 triggered the D8 fallback: 8 IRTAM-free stations against a threshold of 10,
so the main station result is leave-station-out over 5 folds. E002 measured
PyIRI's foF2 error decorrelating with an e-folding length of 1,936 km.

Data: labels for all 49 usable stations, 2010 to 2020, 479 station-years,
255 MB. GAMBIT lists for 2015. Splits frozen in `splits/v1.json`: year test 2014
and 2019, val 2017; 26 storms, 8 test and 5 val; 5 station folds, co-located
instruments kept together (D10 addendum).

## Next action

E008: the same model on the 5 station folds crossed with the year split, for
the transfer radius. Train on the other folds' stations in train years, test
on the held-out fold's stations in the test years. The crossed design keeps
the network from learning a correction at training stations and reading it
out at test stations. It becomes decision D13 when E008 is pre-registered.

1. Re-run the checks in the resume-work skill.
2. Pre-register E008 before writing code: hypothesis, the bar (rung 0 on the
   station folds, 1.049 MHz, since rungs 2 and 3 cannot be fitted there),
   the per-fold sign test and numeric cut points. Get the user's confirmation
   and freeze it.
3. Write `scripts/e008_*.py`, importing E005's functions as
   `scripts/e006_season_drivers.py` does; smoke-test, then run. E005 took
   3.4 min for 3 seeds, so 5 folds at 3 seeds each take about 17 min.
   Use D12's 61 inputs, the 1-day window with day-of-year (E006 found
   day-of-year adds significant skill).

Follow-ups, each its own record: drop driver groups one at a time (F10.7
against Kp, Dst and AE) to see which drivers carry E006's driver skill and
E007's history skill; read out storms, where E007 expects history to matter
most; and look at why GA762 Gakona loses in E005.

## Known data traps

- The stored `f107_81` in `data/drivers.parquet` uses `min_periods=81`, so each
  missing F10.7 day blanks 81 days: 5,832 hours in 2010 to 2020. It is also
  centered, which D11 rules out as an input. Compute the trailing mean from
  the daily column with `min_periods=60` over the full 2009 to 2021 file,
  which leaves no gap. E005 does this; the fetcher is unchanged.

## Open questions

1. Is the mean residual's solar dependence solar or seasonal? E006 gives a
   first answer for the network: drivers carry about 84% of its foF2 gain and
   day-of-year about 30%, overlapping by about 14%. Which drivers, and whether
   F10.7 acts as a solar-cycle clock, is still open.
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
5. What does the literature still change? Alford-Lago et al. 2025, arXiv
   2502.15093, reportedly forecasts foF2 24 h ahead with a transformer against
   PyIRI, at 0.60 MHz against PyIRI's 1.34. That PyIRI figure equals E002's
   pooled 1.344, so check the paper before adding it to `notes/prior_art.md`.
   It also feeds in past ionosonde observations, which this project never
   does. The Vesnin 2014 thesis has a section
   on the spatial limit of assimilative maps, which bears on E002, but its host
   refused the connection. A 2020 JASTP paper, "Improving the ionospheric model
   accuracy using artificial neural network", is reported in search results to
   map IRI spherical-harmonic coefficients to GIM coefficients. Its full text
   returned 403. A summary pass over the 2026 deep learning review found no work
   on transfer to held-out stations.
6. Which truncation? A decorrelation length near 1,900 km falls between lmax 8,
   which resolves about 2,200 km, and lmax 13, about 1,400 km. E005 uses lmax 8
   by the user's choice on 2026-11-16; the sweep is a later record.
7. Does short-range coherence hold at low latitudes? E002 has only 2 low-latitude
   pairs under 1,000 km.
8. OMNI2's time convention. D11's addendum shifts the inputs conservatively,
   so causality holds either way, but the format document was not checked.
9. How much does the model degrade on real-time indices? GFZ has archived
   nowcast Kp since 2019, a test year, so Kp skew is measurable. No archive of
   real-time Dst or AE covers 2010 to 2020.

Open questions 1, 2, 3 and 5 in `notes/method.md` also stand. Its question 4,
geomagnetic against solar, has a first answer in E001, and its question 5,
day-of-year as an input, is settled for E005 by the user's choice.

## Known errors

- The Status section of `notes/method.md` is stale: it still names the gate as
  next. Status belongs here; that section should go or point here.
- The docstring of `src/iricoeff/fetch_drivers.py` says IRI keys its solar
  interpolation on the 81-day mean. Under D1 this project feeds PyIRI the
  daily F10.7.
