# State

Updated 2026-11-30 14:24 MST.

## Baseline

E004 measured rungs 0 to 3 on the frozen splits, E005 trained the first
network on the year split, E008 the first on the storm split, and E010 the
first scored at stations it never trained on. These are
medians of per-station RMSE, foF2 then hmF2; the network line is the median
seed of 3. The bar for each split is marked. E010's line is on the year
test hours, each station scored by the fold network that never saw it, so
its bar is rung 0 there (D7, D15).

| Rung | Year test | Storm test | Station folds |
|---|---|---|---|
| 0 PyIRI as shipped | 1.094 MHz, 30.6 km | 1.499, 40.2 | 1.049, 30.8 (bar) |
| 1 global offset | 1.104, 31.6 | 1.441, 39.5 | 1.027, 31.1 |
| 2 per-station offset | 1.060, 30.1 (bar) | 1.480, 39.8 (bar) | not fittable |
| 3 per station and local time | 1.022, 28.2 | 1.444, 39.0 | not fittable |
| 4 IRTAM | not measured | not measured | not measured |
| E005 network, variant D | 0.851, 27.281 | not read out | not measured |
| E008 network, D12 inputs | by class only | 1.176, 31.664 | not measured |
| E010 network, station held out | 0.900, 29.695 | not read out | not measured |

The forward operator check passes on 2026-11-30: foF2 3.32e-15, worst of six
parameters 4.20e-15 on B1, against a limit of 1e-10. All 14 tests pass. Two
machines have run this project. One runs Python 3.11.18 and torch 2.14.1 and
ran E005 to E007; it holds their models. The other runs 3.13.5 and torch
2.14.0, without the conda environment, and ran E008 to E010 and the E005
re-run. The 2026-11-22 check there gave foF2 2.49e-15.

On the G1 storm split (D13), E009's network has median 0.945 MHz and
28.70 km against PyIRI's 1.190 and 33.95 on the 58 held-out G1 storms.

## Last result

E011, run 2026-11-30: driver history during storms, by the user's request.
Inconclusive. On the 58 held-out G1 storms, the 3-day network beats D12's
1-day network on foF2 at 30, 20 and 37 of 49 stations (31 needed in 2 of 3
seeds). One day beats the latest values alone at 40, 43 and 33. In the
recovery phase, 24 to 72 h after the Kp peak, where longer history was
expected to help, 3 days beats 1 at 29, 20 and 35, and 1 day's median
share is the higher in 2 of 3 seeds. hmF2 is refuted overall and in every
phase. Validation loss is lowest for 1 day. So D12 stands for storms too,
and the final model keeps 61 inputs. Seed spread (up to 20 stations in a
paired count) is as large as any window effect. See
`experiments/E011_storm_window.md` and its figure.

E010, run 2026-11-22: the correction transfers to stations held out of
training. The hypothesis holds, 3 of 3 seeds. Trained on the other 4 station
folds and scored on the held-out fold in 2014 and 2019, the network beats
PyIRI on foF2 at 43 or 44 of 49 stations, median 0.895 to 0.900 against
1.094 MHz, removing 0.28 to 0.30 of PyIRI's MSE at the median station. It
keeps 0.86 of the gain of the same network trained on all 49. The gain
falls with distance to the nearest training station (Spearman -0.56):
median share 0.44 under 500 km, about 0.30 out to 2,000 km, 0.17 beyond,
where only 5 of 9 stations gain. G1 storm hours pass too, 43 of 48. hmF2
transfers poorly: inconclusive at 27 to 29 of 47 (30 needed), share 0.05
against 0.13 when seen. The far losers are polar, auroral and equatorial
sites, so distance and latitude regime are confounded (exploratory). The
seen arm reproduced E008 exactly. See `experiments/E010_station_transfer.md`
and its figure.

E009, run 2026-11-18: a network that treats Kp G1 events as storms, by the
user's request. A second storm split, `splits/g1_v1.json` (D13), holds out
58 of 175 G1 events for test and 30 for validation, by v1's rules. The
hypothesis holds, 3 of 3 seeds: on the held-out G1 storms the network beats
PyIRI on foF2 at all 49 stations in every seed, median 0.94 to 0.96 against
1.19 MHz, removing 0.31 to 0.33 of PyIRI's error, and beats every offset
rung. hmF2 holds at 47 or 48 of 48. Without Kp, Dst and AE it removes 0.18
to 0.19. E008's storm-split network is the Dst counterpart, removing 0.32
to 0.35 on its 8 held-out Dst storms; the two are reported side by side,
not compared, since their training hours differ. See
`experiments/E009_g1_storms.md` and its figure.
The user then decided D14: from E010 on, a storm is a Kp G1 event or
larger, and the storm split is `splits/g1_v1.json`.

E005 re-run, 2026-11-18, in a parallel session (commit afacded): the frozen
E005 protocol repeated into `data/e005_rerun` with per-epoch loss curves.
Every check, RULE and HYPOTHESIS line matches the original; per-station
values differ by at most 1.1e-5 on Python 3.13.5 and torch 2.14.0. See the
addendum to `experiments/E005_first_network.md` and
`experiments/training/E005_year.png`.

E008, run 2026-11-18: how much drivers help by activity class. The user
asked for it, and it ran before the transfer experiment, now E010. On foF2
the network removes the same share of PyIRI's error, about 0.35, in G1
storm windows (Kp 5 or more) as in quiet hours: H1 found no significant
difference, 25, 19 and 22 of 48 stations. On hmF2 the share is larger in G1
windows, 0.17 against 0.13. H2 holds, 3 of 3 seeds: a network trained on
the storm split beats PyIRI on foF2 during the 8 test storms with Dst at or
below -100 nT at 45 or 46 of 47 stations, median 1.18 against 1.50 MHz, and
beats rungs 2 and 3 too. The geomagnetic indices carry the storm skill:
without Kp, Dst and AE the storm share falls from 0.34 to 0.08 to 0.14. In
the year split, that network's test loss climbs steeply after its best
epoch while validation barely moves. See
`experiments/E008_activity_classes.md`, its figure, and
`experiments/training/` for loss curves. Its addendum notes that it read G1
and Dst storms from different networks, so it did not compare the two storm
definitions on equal terms; E009 answers the user's question instead.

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
instruments kept together (D10 addendum). A second storm split,
`splits/g1_v1.json` (D13): 175 Kp G1 events, 58 test and 30 val.

## Next action

E011 is done and not yet committed. The user said to pause after it.
Their order for what follows, 2026-11-30:

1. Which geomagnetic index carries the storm skill: a driver ablation on
   the G1 storm split (Kp against Dst against AE), with D12's window. Not
   drafted. E008 and E009 found that dropping all three together removes
   most of the storm share; this asks which one.
2. A final model for use: trained on all stations, seeds averaged or
   chosen by validation, D12's window (E011 found no reason to lengthen
   it), with E010's held-out numbers as its expected error at a new site.
   It needs its own decision.

Queued, no order set:

- The latitude-regime analysis, drafted as E011 and unnumbered on
  2026-11-30: `experiments/draft_latitude_regime.md` and
  `scripts/draft_latitude_regime.py`. Smoke-tested 2026-11-22. Reads
  `data/e010` only, in seconds. It takes the next free number when run.
- Why hmF2 does not transfer: its seen gain is mostly station-specific.
- Why GA762 Gakona loses, seen (E005) and held out (E010).
- Data task, queued by the user on 2026-11-22, not started: add
  high-latitude ionosondes, so a held-out high-latitude station can have a
  high-latitude training station nearby. E010 has 3 above 60 degrees QD
  (Gakona, Tromso, Jang Bogo), none within 1,800 km of another. Candidates
  are stations with fewer than 9 years of 2010 to 2020, and the 45 without
  coordinates (open question 4). Check coverage first; it may need a new
  data snapshot.

Uncommitted on 2026-11-30: E011's record, script, figure, training curves
and `data/e011`; the latitude draft's rename; the brain's machine fix; and
the 24 E005 to E007 models, which the user's `.gitignore` change now admits.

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
3. The Dst storm split is thin: 485 validation hours from 5 storms, and
   E004's storm intervals overlap across all rungs. Under D14 the storm split
   is the G1 one, with 2,865 validation hours from 30 events and 58 test
   events, which answers this for later records. Why a station's own offset
   does worse than the global one during Dst storms is still open.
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
8. Which F10.7 does PyIRI expect? OMNI2's F10.7 is adjusted to 1 AU, not
   observed, which removes a yearly swing of about 7%. D1 feeds that column
   to PyIRI. Whether PyIRI was built on adjusted or observed flux is not
   checked; `../PyIRI` and its references would say. The network matters
   less here, since day-of-year can absorb a yearly pattern. (The old
   question 8, OMNI2's time convention, was answered on 2026-11-18: D11's
   timing is exact. See D11's second addendum.)
9. How much does the model degrade on real-time indices? GFZ has archived
   nowcast Kp since 2019, a test year, so Kp skew is measurable. No archive of
   real-time Dst or AE covers 2010 to 2020. OMNI2's AE for 1990 to 2020 is
   itself provisional, not final, so every training year of AE is
   provisional; Dst is final through 2020.

Open questions 1, 2, 3 and 5 in `notes/method.md` also stand. Its question 4,
geomagnetic against solar, has a first answer in E001, and its question 5,
day-of-year as an input, is settled for E005 by the user's choice.

## Known errors

None open. On 2026-11-18 the Status section of `notes/method.md` was
replaced by a pointer here, and the docstring of `fetch_drivers.py` no longer
says IRI keys on the 81-day mean.
