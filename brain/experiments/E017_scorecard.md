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
