# E017: the final model's scorecard on the locked test years

Serves: step 5 of the final-model plan in state.md, and the objective's
question of how far the correction transfers. It scores E016's final
model, version 1, once on the test years 2023 and 2024 (D17), which no
record has read. It runs only when the user says so, after E016's record
is complete, and is not rerun for this model version.

Hypothesis: the final model beats the best simple correction on years it
never saw, at a solar maximum stronger than any training year. On the
test years, the seen ensemble has a lower median foF2 RMSE than rung 2 and
beats it at k or more of the n scored stations, k from a one-sided sign
test at 0.05 (E005's rule). Refuted if it beats rung 2 at half of the
stations or fewer.

Secondary, same rule:

- New sites: each station from the E016 fold network that never saw it
  beats rung 0 on foF2.
- Storms: the seen ensemble beats rung 2 on foF2 in the windows of v4's 47
  test G1 events.
- hmF2: the seen ensemble against rung 2, the new-site ensemble against
  rung 0.

Fixed before running:

- Data: `final_data.load(lock_test=False)`, D19's screen applied, test
  hours from `splits/v4.json` where every input and PyIRI exist.
- Models: E016's saved networks, the seen model as the mean correction of
  its 5 seeds, each fold's as the mean of its 3. Baselines as E015, fitted
  on the train hours only: rungs 0, 2 and 3 for the seen model, rung 0 and
  rung 1 fitted without the fold for new sites.
- Checks before the test set is touched, each stopping the run on a
  mismatch: E015's pins; the saved input statistics equal those recomputed
  from the train hours; the seen ensemble's validation foF2 and hmF2
  medians reproduce E016's to the printed precision.
- Metric: per-station RMSE and bias. Scored with at least 100 hours, 50
  for storm subsets (G1 phases, single events). Medians and means across
  stations, the median share of rung 0's MSE removed, paired counts of
  stations where one model beats another, and the median bias.
- Readouts, all reported, none deciding beyond the rules above:
  - all test hours, 2023, 2024;
  - quiet (outside every G1 window, Kp below 5) and G1 windows, with G1
    split into before the peak (-24 to 0 h), day 1 (0 to 24 h) and
    recovery (24 to 72 h), as E011;
  - the May 2024 storm alone, the test G1 event with the highest Kp in
    May 2024;
  - daily F10.7 below 150, 150 to 200, and 200 sfu or more;
  - day (8 to 16 local time) and night (20 to 4);
  - quasi-dipole latitude band, as E012 (low below 20 degrees, mid, high
    at 60 or more), and the polar cap, 75 degrees or more;
  - new sites by distance to the nearest training station: under 500 km,
    500 to 1,500 km, over 1,500 km.
- Intervals: 95% on the median RMSE of each model over the G1 readout from
  1,000 resamples of the test events, as E004.
- Outputs: `data/e017/` with per_station.csv, summary.json and run.log;
  a figure by `scripts/e017_figure.py`.

Not in this scorecard: IRTAM (dropped by the user on 2026-11-30) and a
second score on real-time indices (open question 9; no archive covers
2023 and 2024 for Dst and AE).

Run:

```bash
PYTHONPATH=src python3 scripts/e017_scorecard.py --smoke --out <scratch>   # validation only
PYTHONPATH=src python3 scripts/e017_scorecard.py --out data/e017
```

A smoke run scores the validation years in place of the test years, to
test the code, and never loads test labels.

Date and model: written 2026-12-01, Claude Opus 5.5.

## Run

Run 2026-12-01 at 98270bf, about 3 min, Python 3.13.5. Change: none from
the protocol. The smoke run on the validation years passed every check
and reproduced E016's validation medians from the saved networks. The
first invocation of the real run died at its first output line, while
loading, because the shell could not open `data/e017/run.log` before the
script created the folder; it never reached scoring. The second
invocation is the one scoring run.

Dev check lines, from `data/e017/run.log`:

```
D19 screen: dropped AS237 2014, daytime foF2 below 2 MHz in 61% of hours
D19 screen: dropped KB548 2014, daytime foF2 below 2 MHz in 28% of hours
D19 screen: dropped TK356 2014, daytime foF2 below 2 MHz in 21% of hours
D19 screen: dropped AS237 2015, daytime foF2 below 2 MHz in 30% of hours
check E015 pin rung 0 foF2: 1.125 against 1.125 -> match
check E015 pin rung 2 foF2: 1.077 against 1.077 -> match
check E015 pin rung 0 hmF2: 32.518 against 32.518 -> match
check E015 pin rung 2 hmF2: 31.729 against 31.729 -> match
check input statistics against E016's saved ones -> match
check seen ensemble validation median foF2: 0.866 against E016 0.866 -> match
check seen ensemble validation median hmF2: 28.391 against E016 28.391 -> match
scoring the test years; 17544 hours
foF2 G1, 95% interval of the median RMSE over 47 events: 0 1.535 to 1.785, 2 1.465 to 1.706, 3 1.449 to 1.680, seen 1.167 to 1.349, new 1.181 to 1.374, 1 1.464 to 1.675
hmF2 G1, 95% interval of the median RMSE over 47 events: 0 34.719 to 39.046, 2 34.683 to 39.337, 3 33.662 to 37.991, seen 30.786 to 35.875, new 31.366 to 36.316, 1 34.923 to 39.535
HYPOTHESIS foF2 all seen: median 1.088 against rung 2 1.324, beats rung 2 at 47 of 48 (need 31) -> holds
SECONDARY foF2 all new: median 1.108 against rung 0 1.430, beats rung 0 at 45 of 48 (need 31) -> holds
SECONDARY foF2 G1 seen: median 1.256 against rung 2 1.578, beats rung 2 at 47 of 48 (need 31) -> holds
SECONDARY hmF2 all seen: median 29.633 against rung 2 31.867, beats rung 2 at 39 of 46 (need 30) -> holds
SECONDARY hmF2 all new: median 30.727 against rung 0 32.115, beats rung 0 at 36 of 46 (need 30) -> holds
SECONDARY hmF2 G1 seen: median 32.406 against rung 2 36.911, beats rung 2 at 44 of 45 (need 29) -> holds
```

![E017 scorecard](E017_scorecard.png)

Figure: median share of PyIRI's MSE removed per readout. Blue, the final
model at stations it trained on; orange, the network that never saw the
station; grey, each station's own average offset (rung 2).

Results, test years, medians across scored stations:

| Readout | Stations | PyIRI | Rung 2 | Final model | Share removed | PyIRI bias | Model bias | Never-seen station | Share removed |
|---|---|---|---|---|---|---|---|---|---|
| foF2, all | 48 | 1.430 MHz | 1.324 | 1.088 | 0.297 | -0.43 | +0.02 | 1.108 | 0.269 |
| foF2, 2023 | 48 | 1.409 | 1.325 | 1.122 | 0.296 | -0.45 | +0.03 | 1.146 | 0.277 |
| foF2, 2024 | 41 | 1.325 | 1.268 | 1.051 | 0.264 | -0.40 | +0.21 | 1.079 | 0.199 |
| foF2, G1 storms | 48 | 1.637 | 1.578 | 1.256 | 0.374 | -0.76 | -0.16 | 1.254 | 0.342 |
| foF2, May 2024 storm | 19 | 3.271 | 3.094 | 2.143 | 0.612 | -2.75 | -0.78 | 2.040 | 0.646 |
| foF2, F10.7 200 or more | 46 | 1.817 | 1.663 | 1.200 | 0.525 | -1.22 | -0.08 | 1.244 | 0.502 |
| hmF2, all | 46 | 32.12 km | 31.87 | 29.63 | 0.158 | -2.65 | +0.21 | 30.73 | 0.126 |
| hmF2, 2024 | 39 | 31.52 | 31.52 | 32.06 | 0.078 | -3.88 | +3.31 | 32.81 | 0.038 |
| hmF2, G1 storms | 45 | 36.37 | 36.91 | 32.41 | 0.197 | -0.05 | -1.64 | 33.36 | 0.168 |

The rest is in `data/e017/run.log` and the figure.

- The hypothesis holds: on years it never saw, the final model beats rung
  2 at 47 of 48 stations on foF2 (k 31), median 1.088 MHz against 1.324,
  and removes 0.30 of PyIRI's MSE at the median station. Every secondary
  holds: new sites beat PyIRI at 45 of 48, G1 storms beat rung 2 at 47 of
  48, and hmF2 holds on both axes.
- Only 48 stations have 100 or more foF2 hours in 2023 and 2024, against
  84 on validation; the network shrank after 2022.
- The share is lower than on validation (0.30 against 0.38), as expected
  from the optimism in E016's validation numbers and a test far above the
  training range in solar activity.
- Bias is observed minus predicted, so negative means the prediction is
  too high. PyIRI overestimates foF2 at this solar maximum: median bias
  -0.43 MHz, -1.22 at F10.7 of 200 or more, the known saturation of foF2
  at high flux. The model removes that bias (+0.02, -0.08), and its gain is largest at the highest solar flux (0.53), which
  training barely saw: 0.07% of training hours have F10.7 of 200 or more
  (maximum 257 sfu), against 22% of test hours (maximum 413).
- Storms: in the windows of 47 G1 events the 95% intervals of the median
  RMSE do not overlap (model 1.17 to 1.35 MHz, rung 2 1.47 to 1.71). The
  May 2024 storm, the largest of v4's 260 events (Kp 9.0), is where the model helps
  most: PyIRI's median RMSE at 19 stations is 3.27 MHz with bias -2.75,
  the model's 2.14 with bias -0.78, a share of 0.61. Day 1 after a peak
  has the largest share (0.39) of the three phases.
- New sites keep 0.269 of 0.297 on foF2, 0.90 of the seen gain, as on
  validation. The share falls with distance to the nearest training
  station: 0.41 under 500 km (16 stations), 0.27 at 500 to 1,500 km (23),
  0.12 over 1,500 km (9), as E010 and E012 found.
- Latitude: mid latitudes 0.31 (37 stations), high 0.14 (7), low 0.24 (4,
  too few to read). The polar cap has 2 stations: the final model barely
  helps (0.05) and the network that never saw them is worse than PyIRI
  (-0.17 on foF2, -0.11 on hmF2), as E014 found for Thule and Jang Bogo.
- hmF2 is the weak parameter. Overall it holds (0.16, beats rung 2 at 39
  of 46), but in 2024 the model is worse than PyIRI at the median station
  (32.06 against 31.52 km, beats rung 2 at 23 of 39): PyIRI puts hmF2
  3.9 km too high, and the model lowers it too far, ending 3.3 km too low, and at F10.7 of 200 or more the never-seen network removes nothing
  (0.004). The foF2 correction carries to stronger solar activity; the
  hmF2 correction does not.

Decision: the final model, version 1, is scored. It beats PyIRI and the
best offset baseline on foF2 on years it never saw, at stations it never
saw, and most in storms and at high solar activity. No decision is added;
any change to the model makes a version 2, which needs a new test set or
an explicit decision to reuse this one.

Not verified, at the run:

- Why hmF2 degrades in 2024. Candidates: solar flux beyond the training
  range, fewer and different stations in 2024, or the autoscaled hmF2
  itself; not separated.
- Low latitudes and the polar cap rest on 4 and 2 stations.
- Real-time indices: the test used OMNI2's indices; a nowcast run on
  real-time Kp, Dst and AE would do worse by an unmeasured amount (open
  question 9).
- Whether the 48 stations scored in the test years are representative of
  the 84 on validation; the test station set is decided by which stations
  reported in 2023 and 2024.

## Exploratory, after the run

Decided after seeing the results; not part of the protocol, and nothing
here was used to change the model.

- hmF2 in 2024, at the 39 stations scored in both test years: PyIRI's
  median bias is -3.8 km in 2023 and -3.9 in 2024; the model's is -1.2 and
  +3.3. The station mix does not explain the drop; the model overcorrects
  in 2024.
- The seen model's median correction across stations, by trailing 81-day
  F10.7 over every valid hour 2010 to 2024 (drivers only, no labels):
  hmF2 +2.0 km at 120 to 150 sfu, -0.7 at 150 to 180, -7.8 at 180 to 210,
  -3.2 at 210 to 240; foF2 -0.34, -0.35, -0.85, -0.90 MHz. Training's
  trailing mean never exceeds 157 sfu (95th percentile 132); the test's
  reaches 231 (95th percentile 226). Beyond the training range the foF2
  correction keeps growing in the direction of PyIRI's overestimate, while
  the hmF2 correction jumps and reverses, which looks like unconstrained
  extrapolation rather than a learned dependence. Hypothesis, not tested:
  the hmF2 driver signal is weak and station-specific (E010), so its slope
  with flux is poorly pinned inside the range and arbitrary outside it.

