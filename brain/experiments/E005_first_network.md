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

Starting commit: 61c792b.

Change: to be filled after the run.

Dev check lines: to be filled after the run.

Decision: to be filled after the run.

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
