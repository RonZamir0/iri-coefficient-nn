# E005: the first network, variant D on the year split

Pre-registration, drafted 2026-11-16 and revised 2026-11-17 with the user's
choices, before any network code exists or any E005 data is computed. Frozen
2026-11-17 on the user's confirmation. A change to anything below is a new
experiment.

Serves: variant D of E1 (`PyIRI + basis @ NN(drivers)`) on the year split,
against the baseline ladder. For E3 it is the flattened-window rung with a
72 h window. It does not measure transfer to unseen stations. The crossed
station folds and the transfer radius are E006. Variants A to C, the truncation
sweep and other window lengths, from the latest value alone to several days,
are later records.

Hypothesis: a correction in PyIRI's own spherical-harmonic basis at lmax 8,
driven by near-real-time solar and geomagnetic indices and day-of-year, beats
the per-station offset (rung 2) in years it never trained on. On foF2, its RMSE
beats rung 2's at significantly more than half of the scored stations. Refuted
if it does so at half of them or fewer.

The network has no location input and its correction cannot resolve features
finer than about 2,200 km, so it cannot copy rung 2's per-station offsets. To
beat rung 2 it needs driver-dependent skill. E004 found rung 2 removes only
3.5% of PyIRI's foF2 MSE at the median station, so the bar is low in size but
not one the network gets for free.

## Fixed before running

Data, as in E004 so its numbers carry over:

- Hourly median of records within 7.5 min of each whole UT hour, E001 bounds
  foF2 1 to 20 MHz and hmF2 150 to 600 km. All 49 usable stations, 2010 to
  2020, from `data/labels/`.
- PyIRI as shipped is D1, `basis.predict_day` with the day's OMNI2 F10.7.
  Residual is observed minus PyIRI.

Split: the year axis of `splits/v1.json` (D10), all 49 stations in every set.

- Train: hours labelled train, 8 years, 72 h gaps dropped, storm windows
  assigned by their storm's year.
- Validation: hours labelled val (2017), for early stopping only.
- Test: hours labelled test (2014 and 2019).

Inputs, per label hour H, no latitude, longitude or UT. Every input is a value
known before H, so the model is a nowcast (D11 and its addendum). Each index
enters as its latest available value and every value of the 3 days before it,
flattened into one vector, by the user's choice:

- F10.7 daily, 4 values: the latest day d* and days d* - 1 to d* - 3. d* is
  the current day from 21 UT and the previous day before 21 UT; Penticton
  measures the daily flux near 20 UT.
- F10.7 81-day trailing mean, 1 value: the 81 days ending on d*, computed from
  the daily F10.7 column of the full 2009 to 2021 file with `min_periods=60`.
  The stored centered `f107_81` is not used.
- Kp, 24 values: the last completed 3-hour block, the OMNI2 row at hour
  b0 = 3 floor(H / 3) - 3, and the 23 blocks before it, rows b0 - 3 to b0 - 69.
- Dst, 72 values: OMNI2 rows H - 1 to H - 72.
- log(1 + AE), 72 values: OMNI2 rows H - 1 to H - 72.
- Day-of-year of H, as sin and cos of 2 pi doy / 365.25, 2 values.
- 175 inputs in all.
- Each index is standardized by one mean and standard deviation over train
  hours, shared by all its lags, so the lags stay on a common scale. No labels
  enter this.
- Hours with any missing input or no PyIRI prediction are dropped from every
  set and every rung alike, and the count is reported.
- UT is left out under D5. Day-of-year is in by the user's choice, which
  settles open question 5 of `notes/method.md` for this record. Separating
  solar from seasonal effects is left to a later feature analysis.

Model:

- MLP 175 -> 64 -> 64 -> 162, GELU, no dropout. The head gives 81
  coefficients per parameter at lmax 8 (D5), 25,954 weights in all.
- dC for parameter p is the head output times s_p, PyIRI's residual standard
  deviation for p over the train set, so the head works in units of D6.
- The head's weights and bias start at zero, so the untrained network is
  exactly PyIRI.
- Prediction: `pyiri + einsum('tk,tsk->ts', dC_p, F_SH)`. F_SH holds the first
  81 rows of `basis.build` for the hour's own year and month (Apex on day 15)
  at UT 0 to 23 and the 49 stations, stored as (month, UT, station, mode),
  about 50 MB in float32. It is added after the month blend and solar
  interpolation, under D4. Using the hour's own month rather than blending two
  is a choice made here.

Training:

- Loss as D6: the masked MSE of foF2 over s_foF2 squared plus that of hmF2 over
  s_hmF2 squared, over the station-hours present in the batch.
- AdamW, learning rate 1e-3, weight decay 1e-4, batches of 256 hours shuffled
  within the train set, at most 200 epochs.
- Early stopping on the same loss over the validation set, patience 20 epochs,
  keeping the best epoch's weights. Epoch 0, the untrained PyIRI, is a
  candidate, so the network can come out as rung 0.
- 3 seeds. CPU, float32. Hyperparameters are judgment calls, kept as drafted
  by the user's choice, and not tuned.

Baselines: rungs 0 to 3 exactly as E004 defines them, fitted on this record's
train hours and scored on its test hours, on the same station-hours as the
network. Bar is rung 2 (D7). Rung 3 is reported as a stronger reference.

Metric and readout:

- RMSE per station and parameter on the test hours. A station is scored with
  at least 100 test hours.
- Summaries per seed: median and mean RMSE across scored stations, median
  share of rung 0's MSE removed, and the count of stations beating each rung.
  Never a pooled RMSE.

Decision rule, foF2 on the test hours, applied to each seed:

- A seed passes if its median RMSE is below rung 2's and it beats rung 2 at k
  of n scored stations, where a one-sided sign test gives P(Binom(n, 0.5) >= k)
  below 0.05. At n = 49 that is k of 31 or more.
- Holds: at least 2 of 3 seeds pass.
- Refuted: at least 2 of 3 seeds beat rung 2 at n / 2 stations or fewer.
- Otherwise inconclusive.
- Recorded either way: whether the network also beats rung 3, and whether it
  beats rung 1 at more than half the stations. Failing rung 1 means it learned
  little beyond a constant offset.

Secondary, reported but not deciding:

- hmF2, by the same rule against rung 2.
- Each test year alone. 2014's mean F10.7 of 146 exceeds every training year,
  at most 123, so it tests solar extrapolation; 2019 is the deep minimum.
- Storms are not read out: the year test holds 1 storm, in 2014 (D10).

Sanity checks, printed before any result:

- `python -m iricoeff.basis`.
- Rung 0's pooled 2015 RMSE over the 46 stations with 2015 files reproduces
  E002, foF2 1.344 MHz and hmF2 32.299 km.
- On E004's station-hours, the year-split medians reproduce E004: rung 0 foF2
  1.094 MHz and hmF2 30.559 km, rung 2 foF2 1.060 MHz and hmF2 30.090 km. If
  either check fails, stop and find out why.
- Every F_SH value of mode 0 is 1, so a degree-0 coefficient c adds exactly c
  everywhere.
- The untrained network reproduces rung 0 on the test hours to 1e-6 in
  float32.

Outputs: `scripts/e005_first_network.py` writes `data/e005/per_station.csv`,
`data/e005/summary.json` and each seed's training curve. The figure, per
station RMSE of the network against rung 2, is
`brain/experiments/E005_first_network.png`, made by `scripts/e005_figure.py`.

Date and model: drafted 2026-11-16, revised 2026-11-17, Claude Opus 5.5.
Network variant D, MLP, lmax 8, flattened 72 h driver window.

Starting commit: drafted on 61c792b. The run started from dcfab68, which holds
this record and the script exactly as frozen.

Run: 2026-11-17 10:31 MST, Claude Opus 5.5, Apple M1 Pro CPU, Python 3.11.18,
torch 2.14.1. `PYTHONPATH=src python3 scripts/e005_first_network.py --out
data/e005`, log in `data/e005/run.log`. Total 3.4 min, of which load 65 s.

Change: none from the frozen design. No station, year or seed is missing.
351 train hours dropped for a missing input or PyIRI prediction, none in
validation or test. Early stopping ended every seed well inside the budget:
best epochs 21, 7 and 13 of 41, 27 and 33 run. Rung 3 fell back to rung 2 for
1 foF2 and 25 hmF2 station-hour cells, as E004's fitting allows.

Dev check lines:

```
  foF2     max relative error 3.32e-15
  B1       max relative error 4.20e-15
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check 2015 rung 0 hmF2: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
check E004 year rung 0 foF2: median 1.094 against 1.094 -> match
check E004 year rung 2 foF2: median 1.060 against 1.060 -> match
check E004 year rung 0 hmF2: median 30.559 against 30.559 -> match
check E004 year rung 2 hmF2: median 30.090 against 30.090 -> match
check F_SH mode 0: max |value - 1| 0.00e+00
train: 69720 hours, 351 dropped for missing inputs or PyIRI
val: 8760 hours, 0 dropped for missing inputs or PyIRI
test: 17520 hours, 0 dropped for missing inputs or PyIRI
D6 scale, PyIRI residual SD over train cells: foF2 1.164, hmF2 33.564
check untrained network: max |correction| on test hours 0.00e+00
  seed 0 epoch 0: train 2.0249 val 2.0274
  seed 0 epoch 1: train 1.6679 val 1.5727 best 1.5727 at 1 (1.2 s)
RULE foF2 seed 0: median 0.851 vs rung 2 1.060, beats rung 2 at 47 of 49 (need 31) -> pass; beats rung 3 at 46 of 49, median vs rung 3 1.021; beats rung 1 at 48 of 49
RULE foF2 seed 1: median 0.839 vs rung 2 1.060, beats rung 2 at 48 of 49 (need 31) -> pass; beats rung 3 at 48 of 49, median vs rung 3 1.021; beats rung 1 at 48 of 49
RULE foF2 seed 2: median 0.852 vs rung 2 1.060, beats rung 2 at 48 of 49 (need 31) -> pass; beats rung 3 at 48 of 49, median vs rung 3 1.021; beats rung 1 at 48 of 49
HYPOTHESIS foF2: 3 of 3 seeds pass -> holds
RULE hmF2 seed 0: median 27.234 vs rung 2 30.090, beats rung 2 at 43 of 47 (need 30) -> pass; beats rung 3 at 37 of 47, median vs rung 3 28.223; beats rung 1 at 46 of 47
RULE hmF2 seed 1: median 27.388 vs rung 2 30.090, beats rung 2 at 43 of 47 (need 30) -> pass; beats rung 3 at 34 of 47, median vs rung 3 28.223; beats rung 1 at 45 of 47
RULE hmF2 seed 2: median 27.281 vs rung 2 30.090, beats rung 2 at 44 of 47 (need 30) -> pass; beats rung 3 at 35 of 47, median vs rung 3 28.223; beats rung 1 at 46 of 47
SECONDARY hmF2: 3 of 3 seeds pass -> holds
```

Median share of rung 0's MSE removed, foF2, all test hours, from the same log:

```
     net: median 0.851 MHz, mean 0.977, median share of rung-0 MSE removed +0.367, beats 0 at 48, beats 1 at 48, beats 2 at 47, beats 3 at 46
     net: median 0.839 MHz, mean 0.958, median share of rung-0 MSE removed +0.387, beats 0 at 49, beats 1 at 48, beats 2 at 48, beats 3 at 48
     net: median 0.852 MHz, mean 0.964, median share of rung-0 MSE removed +0.376, beats 0 at 48, beats 1 at 48, beats 2 at 48, beats 3 at 48
```

Rung 3 removes 0.130 on the same hours. hmF2: the network removes 0.141,
0.137 and 0.139, rung 3 0.078.

Each test year alone, foF2, network median against rung 2, seeds 0, 1, 2:

- 2014, 45 stations: 0.938, 0.914, 0.918 MHz against 1.195. Beats rung 2 at
  43, 45 and 45. The solar extrapolation year does not break the network.
- 2019, 46 stations: 0.697, 0.695, 0.691 MHz against 0.865. Beats rung 2 at
  44, 45 and 44.

hmF2 is weaker in 2014: beats rung 2 at 24, 23 and 25 of 33 stations.

Figure: `E005_first_network.png`, by `scripts/e005_figure.py`. One dot per
station, the network's foF2 and hmF2 test RMSE relative to rung 2, against
geographic latitude. On foF2 only GA762 (Gakona, 62.4 N) loses at every
seed, by 14% to 25%. AT138 (38.0 N) is split across seeds. The largest gains,
29% to 38% at the median seed, are at European stations from 50 N to 55 N:
MZ152 Warsaw, DB049 Dourbes, RL052 Chilton, JR055 Juliusruh and FF051
Fairford. Warsaw has only 160 test hours. On hmF2, AT138, WI937 and MZ152 lose
at every seed, the last on 159 test hours.

Decision: the hypothesis holds, 3 of 3 seeds, by the frozen rule. hmF2 holds
too, as a secondary. The network also beats rung 3 at 46 to 48 of 49
stations on foF2 and rung 1 at 48. Rung 3 is a free offset per station and
local-time hour, which a fixed coefficient correction mostly cannot beat, so
the gain has to depend on time: on season, the drivers or both. This record
cannot say which, because day-of-year is an input. Most of the gain arrives
in epoch 1: validation loss falls from 2.027 to 1.573, and the best epoch
reaches only about 1.51.

This is not transfer. Every test station also trained, in other years, so the
network can fit a smooth correction to the places it has seen. E008, the
same model on the station folds crossed with the year split, is next, and it
decides whether any of this transfers. The bar there is rung 0, 1.049 MHz on
the station folds.

Not verified, after the run:

- How much of the gain is seasonal, from day-of-year, and how much comes from
  the solar and geomagnetic drivers. An ablation that drops day-of-year, or
  shuffles the drivers, would separate them; it is exploratory and not run.
- Overfitting. Train loss keeps falling while validation flattens after epoch
  10 and rises slightly, and early stopping handles it. The gap between train
  and validation also mixes in the change of year, so it is not a clean
  measure.
- Why GA762 Gakona loses. TR170 Tromso, further poleward at 69.6 N, gains
  14%, so latitude alone does not explain it. One untested guess: few
  stations sit near Gakona's longitude, -145, so distant stations may set the
  correction there.
- Storm hours were not read out, as the design says.

Not verified, at drafting:

- Whether the training budget suffices. Estimated a few minutes per run on CPU,
  not measured.
- Whether 2017 is a good early-stopping target. Its mean F10.7 is 77, against
  146 in 2014 and 70 in 2019, so it may favour corrections tuned for quiet sun.
- The per-month basis for the correction was not measured against a two-month
  blend.
- OMNI2's time convention. The input shifts above are conservative: if OMNI2
  labels hours differently, the inputs are an hour staler than needed but
  still causal.
- How much the model degrades on real-time Kp, Dst and AE rather than the
  definitive values it trains on. Not part of this record.
- The Kp window reaches back up to 74 h before H and the F10.7 days up to
  about 4 days, beyond D10's 72 h gap. The gap guards labels, and these are
  drivers only, so no test label enters training, but a training hour just
  after a test period can see that period's drivers.
- Whether 175 inputs against 69,720 training hours overfit, fewer once hours
  with missing inputs drop. Weight decay and early stopping are the only
  guards, and the hidden width stays 64.

## Addendum 2026-11-18: re-run with training curves

Why: the standing rule from 2026-11-18 says every trained network, re-runs
included, logs pooled train, validation and test loss after each epoch and
plots them. The original run logged pooled train loss only at epoch 0. This
re-run repeats the frozen protocol with that logging added. Design,
hyperparameters, seeds and the rule are unchanged, and `data/e005` is left
as checked.

Change: `main()` in `scripts/e005_first_network.py` now passes
`monitor={"train": tr, "test": te}` to `train` (train only in a smoke run)
and calls `plot_training` after the seeds. The monitor computes losses under
`no_grad` and draws no random numbers, so it cannot change training or
stopping. A smoke run into the scratchpad passed first.

Run: 2026-11-18 16:14 MST, from 6ab5a33 plus that uncommitted edit, Claude
Opus 5.5, Apple M3 CPU, Python 3.13.5, torch 2.14.0 (the original used an
Apple M1 Pro, Python 3.11.18 and torch 2.14.1). `PYTHONPATH=src python3
scripts/e005_first_network.py --out data/e005_rerun`, log in
`data/e005_rerun/run.log`. Total 3.7 min, of which load 89 s.

Check lines:

```
  foF2     max relative error 2.49e-15
  B1       max relative error 4.49e-15
  seed 0: stopped at epoch 41, best epoch 21, val 1.5130
  seed 1: stopped at epoch 27, best epoch 7, val 1.5030
  seed 2: stopped at epoch 33, best epoch 13, val 1.5001
RULE foF2 seed 0: median 0.851 vs rung 2 1.060, beats rung 2 at 47 of 49 (need 31) -> pass; beats rung 3 at 46 of 49, median vs rung 3 1.021; beats rung 1 at 48 of 49
RULE foF2 seed 1: median 0.839 vs rung 2 1.060, beats rung 2 at 48 of 49 (need 31) -> pass; beats rung 3 at 48 of 49, median vs rung 3 1.021; beats rung 1 at 48 of 49
RULE foF2 seed 2: median 0.852 vs rung 2 1.060, beats rung 2 at 48 of 49 (need 31) -> pass; beats rung 3 at 48 of 49, median vs rung 3 1.021; beats rung 1 at 48 of 49
HYPOTHESIS foF2: 3 of 3 seeds pass -> holds
SECONDARY hmF2: 3 of 3 seeds pass -> holds
```

Match: every check, RULE, HYPOTHESIS and SECONDARY line is identical to
`data/e005/run.log`, as are the best and stopping epochs. The operator check
differs from the original, 2.49e-15 against 3.32e-15 on foF2, both far below
1e-10. Below the printed precision the runs are not bit-identical: per-station
RMSE and bias in `per_station.csv` differ by at most 1.1e-5, and validation
loss by epoch by at most 4.8e-7. The cause, Python and torch builds or
otherwise, was not tested.

Training curves: `brain/experiments/training/E005_year.png`. Validation falls
from 2.027 to about 1.57 in epoch 1 and reaches its minimum, 1.500 to 1.513,
by epoch 7 to 21. After that it is flat to slowly rising: 0.010 to 0.030
higher at the stopping epoch, while train loss keeps falling. At the best
epoch pooled train loss is 1.33 to 1.38, validation 1.50 to 1.51 and test
1.74 to 1.77, so test sits about 0.36 to 0.44 above train. The three sets are
different years, and 2014's high flux is in test, so these gaps mix year
difficulty with overfitting. Test loss bottoms at epochs 6 to 10 and is within
0.035 of that minimum at the kept epoch; it is shown for inspection only.
