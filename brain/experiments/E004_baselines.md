# E004: the baseline ladder on the frozen splits

Serves: the baselines in objective.md, rungs 0 to 3. They set the bars every
network result is judged against. Rung 4, IRTAM, needs IRTAM coefficients
beyond 2015 and is not part of this record.

The rungs. A baseline is a simple correction to PyIRI that needs no drivers and
no network. The objective lists them as a ladder: each rung allows a more
detailed correction than the one below it, so the network has to beat
progressively harder bars. Each rung adds a constant offset, learned from
training data, to PyIRI's prediction:

| Rung | Name | Offset added to PyIRI | Number of offsets |
|---|---|---|---|
| 0 | PyIRI as shipped | none | 0 |
| 1 | global offset | one average error, the same everywhere and always | 1 |
| 2 | per-station offset | each station's own average error | 1 per station |
| 3 | per-station and local-time offset | each station's average error at each hour of local time | 24 per station |
| 4 | IRTAM | IRTAM's own assimilative correction; not in this record | |

For example, if PyIRI reads 0.5 MHz low on average at Boulder, rung 2 adds
0.5 MHz to every Boulder prediction. If it reads 0.8 MHz low there in the
afternoon and 0.2 MHz low at night, rung 3 adds those amounts at those hours.
None of the rungs responds to solar or geomagnetic conditions, so whatever error
they leave is the part a network driven by those conditions might explain.

Rungs 2 and 3 need data from the station they correct, so they cannot be used
at a station held out of training.

Hypothesis: per-station offsets carry over between years. On the year test
(2014 and 2019), rung 2 beats rung 0 on foF2 RMSE at more than half of the
scored stations. Refuted if it does so at half or fewer, which would mean
station offsets drift between years and rung 2 is a weak bar.

Fixed before running:

- Data unit: the hourly median of records within 7.5 min of each whole hour,
  as in E001, with the E001 bounds foF2 1 to 20 MHz and hmF2 150 to 600 km,
  which also remove the 110 MHz and sub-150 km autoscaling records. All 49
  usable stations, 2010 to 2020, from `data/labels/`.
- PyIRI as shipped is D1: `IRI_density_1day` blending through
  `basis.predict_day`, with daily F10.7 from OMNI2. Days with no F10.7 have no
  prediction and are dropped from every rung alike.
- Residual: observed minus PyIRI. Each rung predicts PyIRI plus an offset:
  - Rung 0: no offset.
  - Rung 1: the mean residual over all training station-hours.
  - Rung 2: the mean residual over each station's training hours. A station with
    fewer than 100 training hours falls back to rung 1.
  - Rung 3: the mean residual per station and local-time hour, local time being
    UT plus longitude / 15 h, floored. A bin with fewer than 20 training hours
    falls back to that station's rung 2.
  Offsets are means, not medians, since the network's loss is a squared error.
- Splits from `splits/v1.json`, gap hours dropped from fitting and scoring:
  - Year: fit on train hours, score on the test hours, all stations.
  - Storm: fit on train hours, score on the 8 test storm windows, all stations.
  - Station: the 5 folds. Rung 1 is fitted on the other four folds, all hours,
    and scored on the held-out fold, all hours. Rungs 2 and 3 cannot be fitted
    at a held-out station (D7), so only rungs 0 and 1 are scored.
- Metric: RMSE per station and parameter, in MHz and km. A station is scored on
  a split if it has at least 100 scored hours, 50 on the storm split. The
  summaries are the median and mean across scored stations, never a pooled
  RMSE (objective.md), plus the median share of rung 0's MSE removed, and the
  count of stations where each rung beats rung 0. The storm split's median
  across stations gets a 95% interval from 1,000 resamples of the 8 test
  storms. Per station, the station split also records the distance to the
  nearest station in the training folds, for later transfer curves.
- Pipeline check, before anything else is reported: rung 0's pooled RMSE in
  2015 over the 46 stations with 2015 files must reproduce E002, foF2 1.34 MHz
  and hmF2 32.3 km, to the printed precision. If it does not, stop and find out
  why.
- Bars, as in objective.md and D7: rung 2 on the year and storm splits, rung 0
  on the station split. Rung 3 is reported as a stronger reference and does not
  replace the bar.
- Flag, not a stop rule: if rung 3 removes more than 80% of rung 0's foF2 MSE at
  the median station on the year test, little is left for the drivers to
  explain, and state.md records that as a risk to the objective.

Date and model: 2026-11-11. Claude Opus 5.5. No network trained.

Starting commit: 186c913.

Change: none to the method. `scripts/e004_baselines.py` writes
`data/e004/per_station.csv` (every station, split, fold, parameter and rung,
with n, RMSE, bias and distance to the nearest training station) and
`data/e004/summary.json`. Runtime 1 min 40 s.

Dev check lines:

```
foF2     max relative error 2.49e-15
stations 49, hours 96432, days without F10.7 3, label vs inventory coordinates differ by at most 0.0000 deg
foF2: 1291 records removed by bounds (1.0, 20.0); station-hours 2067479, per station min 14242 median 42153 max 72213
hmF2: 22077 records removed by bounds (150.0, 600.0); station-hours 1634912, per station min 0 median 33340 max 71247
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check 2015 rung 0 hmF2: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
year foF2: 49 stations scored
  rung 0: median 1.094 MHz, mean 1.209, median share of rung-0 MSE removed +0.000, beats rung 0 at 0 of 49
  rung 1: median 1.104 MHz, mean 1.187, median share of rung-0 MSE removed +0.033, beats rung 0 at 36 of 49
  rung 2: median 1.060 MHz, mean 1.154, median share of rung-0 MSE removed +0.035, beats rung 0 at 36 of 49
  rung 3: median 1.022 MHz, mean 1.114, median share of rung-0 MSE removed +0.127, beats rung 0 at 48 of 49
year hmF2: 47 stations scored
  rung 0: median 30.559 km, mean 35.023, median share of rung-0 MSE removed +0.000, beats rung 0 at 0 of 47
  rung 1: median 31.573 km, mean 35.100, median share of rung-0 MSE removed -0.013, beats rung 0 at 20 of 47
  rung 2: median 30.090 km, mean 33.706, median share of rung-0 MSE removed +0.015, beats rung 0 at 32 of 47
  rung 3: median 28.220 km, mean 32.584, median share of rung-0 MSE removed +0.079, beats rung 0 at 44 of 47
storm foF2: 47 stations scored
  rung 0: median 1.499 MHz, mean 1.534, ..., median 95% 1.213 to 1.744
  rung 1: median 1.441 MHz, mean 1.494, median share of rung-0 MSE removed +0.058, beats rung 0 at 41 of 47, median 95% 1.187 to 1.667
  rung 2: median 1.480 MHz, mean 1.514, median share of rung-0 MSE removed +0.021, beats rung 0 at 28 of 47, median 95% 1.205 to 1.669
  rung 3: median 1.444 MHz, mean 1.489, median share of rung-0 MSE removed +0.045, beats rung 0 at 35 of 47, median 95% 1.191 to 1.659
storm hmF2: 37 stations scored
  rung 0: median 40.195 km, mean 42.398, ..., median 95% 35.093 to 44.354
  rung 1: median 39.450 km, mean 41.737, median share of rung-0 MSE removed +0.033, beats rung 0 at 30 of 37, median 95% 34.723 to 44.163
  rung 2: median 39.824 km, mean 41.207, median share of rung-0 MSE removed +0.019, beats rung 0 at 23 of 37, median 95% 34.924 to 43.247
  rung 3: median 38.960 km, mean 40.268, median share of rung-0 MSE removed +0.058, beats rung 0 at 31 of 37, median 95% 33.776 to 42.257
station foF2: 49 stations scored
  rung 0: median 1.049 MHz, mean 1.172, ...
  rung 1: median 1.027 MHz, mean 1.165, median share of rung-0 MSE removed +0.016, beats rung 0 at 30 of 49
station hmF2: 48 stations scored
  rung 0: median 30.796 km, mean 34.190, ...
  rung 1: median 31.085 km, mean 34.120, median share of rung-0 MSE removed +0.007, beats rung 0 at 28 of 48
HYPOTHESIS: year test foF2, rung 2 beats rung 0 at 36 of 49 -> holds
FLAG: rung 3 removes 0.127 of rung-0 foF2 MSE at the median station on the year test vs 0.8 -> not raised
```

The basis line is from `python -m iricoeff.basis` on 186c913. Lines marked
"..." drop rung 0's trivial share and count. Fallbacks: on the year split 1
station-hour bin for foF2, and for hmF2 1 station and 25 bins; on the storm
split none for foF2, and 1 station and 24 bins for hmF2. One station has no hmF2
at all.

Decision: the hypothesis holds, narrowly in effect. Rung 2 beats rung 0 at 36
of 49 stations on the year test, but removes only 3.5% of rung 0's foF2 MSE at
the median station. Where it loses, it loses by at most 0.03 MHz.

The main finding is that fixed offsets explain little of PyIRI's error. Even
rung 3, a separate offset for every station and local-time hour, removes 12.7%
of foF2 MSE and 7.9% of hmF2 MSE at the median station. About 87% of the foF2
error is not a fixed offset by station and local time. It varies with season,
solar activity and day-to-day conditions, which is what the drivers have to
explain. The flag is not raised.

The bars, fixed by the plan:

| Split | Bar | foF2 median | hmF2 median |
|---|---|---|---|
| Year | rung 2 | 1.060 MHz | 30.09 km |
| Storm | rung 2 | 1.480 MHz | 39.82 km |
| Station | rung 0 | 1.049 MHz | 30.80 km |

On the storm split rung 2 is the weakest offset: rung 1 (1.441 MHz) and rung 3
(1.444 MHz) both beat it, and rung 1 beats rung 0 at 41 of 47 stations against
28 for rung 2. During storms a station's quiet-time offset is a worse guess than
the global one. The bar stays rung 2 as pre-registered, but a network result on
storms is reported against rungs 1 and 3 as well. The storm intervals are wide:
every rung's median sits inside rung 0's interval, from 8 test storms.

On the year split rung 1 has a higher median RMSE than rung 0 but a lower mean.
It helps 36 stations a little and hurts the rest more.

Next: the network. E1's variant D on the station folds, against rung 0, with the
transfer curve from `nearest_train_km`.

Not verified:

- Why rung 2 is weaker than rung 1 during storms. A shift of the mean during
  storms, common to all stations, would explain it; that was not measured.
- Whether 2014 and 2019 differ. The year test pools a solar maximum and a deep
  minimum, and the rungs were not scored per year.
- Whether a local-time offset per season, a rung 3 with month bins, would close
  more of the gap. It is not in the objective's ladder.
- Rung 4, IRTAM.
