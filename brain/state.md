# State

Updated 2026-11-17 00:20 MST.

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

The forward operator check passes on 2026-11-16: foF2 3.32e-15, worst of six
parameters 4.20e-15 on B1, against a limit of 1e-10. The daily blend matches
`IRI_density_1day` to 3.2e-15. All 14 tests pass.

## Last result

E004: fixed offsets explain little of PyIRI's error. Even rung 3, an offset per
station and local-time hour, removes 12.7% of foF2 MSE and 7.9% of hmF2 MSE at
the median station on the year test. On storms a station's own offset does worse
than the global one, and every rung's median sits inside rung 0's interval from
8 test storms. See `experiments/E004_baselines.md`.

Sessions of 2026-11-16 and 17, no new result. Decided D11: the model is a
nowcast with near-real-time inputs only, and forecasting is out of scope, after
a subagent review of real-time sources (latencies and sources are summarized in
D11). Pre-registered and froze E005 on the year split, and wrote and
smoke-tested its script. The crossed station design moved to E006.

E003 triggered the D8 fallback: 8 IRTAM-free stations against a threshold of 10,
so the main station result is leave-station-out over 5 folds. E002 measured
PyIRI's foF2 error decorrelating with an e-folding length of 1,936 km.

Data: labels for all 49 usable stations, 2010 to 2020, 479 station-years,
255 MB. GAMBIT lists for 2015. Splits frozen in `splits/v1.json`: year test 2014
and 2019, val 2017; 26 storms, 8 test and 5 val; 5 station folds, co-located
instruments kept together (D10 addendum).

## Next action

E005, the first network, is pre-registered and frozen in
`experiments/E005_first_network.md`: variant D, MLP, lmax 8, causal drivers
(D11 and its addendum) as a flattened 72 h window: every Kp, Dst and AE value
and 4 daily F10.7 values, plus the trailing 81-day mean and day-of-year, 175
inputs. Trained on all 49 stations and tested in 2014 and 2019 against rung 2.
Later records vary the window, from the latest value alone to several days,
and check for overfitting.

`scripts/e005_first_network.py` is written and passed a smoke run on
2026-11-17 (one seed, 3 epochs, no test readout): all sanity checks match,
including E002's 2015 RMSE and E004's year-split medians for rungs 0 and 2.
Load takes about 66 s and an epoch about 1.2 s. Next, in order:

1. Re-run the checks in the resume-work skill.
2. The full run, in the background:
   `PYTHONPATH=src python3 scripts/e005_first_network.py --out data/e005`,
   about 15 minutes at most. Keep its log; the record pastes its exact lines.
3. Fill the record's Change, Dev check lines, Decision and Not verified from
   that log, applying the frozen rule as written.
4. `scripts/e005_figure.py`, per-station RMSE of the network against rung 2,
   into `experiments/E005_first_network.png`. Load the dataviz skill first.
5. Update this file with the result, and the baseline table if a network
   line belongs there.

After E005: E006, the same model on the 5 station folds crossed with the year
split, for the transfer radius. The crossed design keeps the network from
learning a per-hour correction at training stations and reading it out at
test stations; it becomes decision D12 when E006 is pre-registered.

## Known data traps

- The stored `f107_81` in `data/drivers.parquet` uses `min_periods=81`, so each
  missing F10.7 day blanks 81 days: 5,832 hours in 2010 to 2020. It is also
  centered, which D11 rules out as an input. Compute the trailing mean from
  the daily column with `min_periods=60` over the full 2009 to 2021 file,
  which leaves no gap. E005 does this; the fetcher is unchanged.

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
