# E009: a network that treats G1 events as storms

Pre-registration, drafted 2026-11-18 before any E009 code exists or any E009
network is trained. Frozen 2026-11-18 on the user's confirmation. A change
to anything below is a new experiment. The G1 split's counts below were
measured from Kp only, with no labels or results.

Serves: E3's storm readout, by the user's request. One network treats Kp G1
events as storms and another treats Dst storms as storms, and each is judged
in its own field: against PyIRI on its own held-out storms. The Dst network
already exists: E008's storm split, trained outside 13 Dst storms and tested
on 8. This record trains the G1 network the same way. The two are reported
side by side, not compared by any test.

Hypothesis: a network trained with G1 events held out by storm improves on
PyIRI during those held-out G1 storms. On foF2, it beats PyIRI (rung 0) at
significantly more than half of the scored stations. Refuted if it does so
at half of them or fewer.

Why it might fail: E008's year split found the network keeps its quiet-time
share in G1 windows, so G1 storms should be within reach. But this split
holds out 88 of 175 events and drops 72 h around each, so training loses
about a fifth of its hours, and the storms it learns from are fewer.

## The G1 split

Built by the rules of v1's storm split (D10), with G1 events in place of Dst
storms, and frozen as `splits/g1_v1.json` by `scripts/make_splits_g1.py`
before training. It becomes decision D13 on freezing.

- G1 event: a run of 3-hour blocks with Kp of 5 or more (5- excluded), its
  peak the first hour of the run's highest block, peaks within 72 h merged
  into the higher. The same definition as E008, 175 events in 2010 to 2020.
- Window: 24 h before the peak to 72 h after, as v1.
- In time order, every third event is test and every sixth of the rest
  validation, by v1's own `storm_split` function: 58 test, 30 validation, 87
  train.
- G1 windows overlap often. The file lists train events first, then
  validation, then test, so a held-out window is never overwritten by a
  training one; checked, no held-out window loses an hour.
- 72 h gaps, as v1. Hours: train 76,178, validation 2,865, test 5,626,
  gap 11,763. The Dst split has 93,299, 485, 776 and 1,872.
- Test events span every year: 2, 6, 7, 5, 4, 11, 9, 7, 3, 3 and 1 from 2010
  to 2020. 763 test hours lie inside Dst windows, so some test events are
  also major storms.

## Fixed before running

Everything is as E008's storm split, with the G1 split in place of v1's
storm split: D12's 61 inputs, the same hours rule, standardization over this
split's train hours, E005's model, loss (D6), optimizer, batch, epochs,
patience, early stopping on the validation storms with epoch 0 a candidate,
seeds 0, 1 and 2. The script imports E005's, E007's and E008's functions.

Arms, 3 seeds each, 6 networks:

- D: all drivers, D12's 61 inputs.
- NG: no geomagnetic indices, daily F10.7, the 81-day mean and day-of-year,
  5 inputs, as E008.

Baselines: rungs 0 to 3 as E004, fitted on this split's train hours and
scored on the same station-hours as the networks.

Metric: RMSE per station on the test hours. A station is scored with at
least 50 test hours, as E004 and E008 on storm splits. Medians across
stations, never a pooled RMSE. share_X = 1 - (RMSE_X / RMSE_rung0)^2.

Decision rule, foF2, arm D, applied once:

- A seed passes if D's median RMSE is below rung 0's and D beats rung 0 at
  k or more of n scored stations, k from E005's one-sided sign test.
- Holds: at least 2 of 3 seeds pass.
- Refuted: at least 2 of 3 seeds beat rung 0 at n / 2 or fewer.
- Otherwise inconclusive.

Reported, not deciding:

- E005's rule against rung 2, and counts against rungs 1 and 3.
- Median share and absolute RMSE reduction for D and NG, with 95% intervals
  from 1,000 resamples of the 58 test events.
- D against NG: stations where D beats NG and the median share_D - share_NG.
- hmF2 by the same rule.
- E008's storm-split numbers for the Dst network, quoted beside these for
  observation, with no test between them.
- Best validation loss and epoch of each network, and the training curves.

Training curves: every network logs the loss over its whole train,
validation and test sets after every epoch, drawn into
`brain/experiments/training/` in plain words. Test loss is for watching the
fit only.

Sanity checks, printed before any result; a failure stops the run:

- E005's checks by the shared code: E002's 2015 rung 0, E004's year and
  storm medians, F_SH mode 0, and each untrained network matching rung 0.
- The G1 split file reproduces the counts above: 175 events, 87, 30 and 58,
  and the hour counts by label.
- Input counts 61 and 5.

Outputs: `scripts/e009_g1_storms.py` writes `data/e009/per_station.csv`,
`data/e009/summary.json`, and each network's curve and model. The figure is
`brain/experiments/E009_g1_storms.png` from `scripts/e009_figure.py`: per
station, PyIRI's foF2 and hmF2 error against the network's on the held-out
G1 storms, with E008's Dst network beside it in its own panel.

Cost: 6 networks, about 5 min.

Date and model: drafted 2026-11-18, Claude Opus 5.5. Network variant D,
MLP, lmax 8, D12's 1-day window.

Starting commit: 6ab5a33, with this session's changes uncommitted.

Not verified, at drafting:

- The G1 and Dst networks differ in their training hours as well as their
  storm definition, so their numbers are not comparable, only each against
  PyIRI.
- A G1 window's first 24 h come before the peak and are often quiet.
- Quiet time is not held out by either storm split. Quiet-time skill is in
  E008's year split.

## Run

Run: 2026-11-18 16:42 MST, Claude Opus 5.5, Apple M3 CPU, Python 3.13.5,
torch 2.14.0. `PYTHONPATH=src python3 scripts/e009_g1_storms.py --out
data/e009`, log in `data/e009/run.log`. Total 6.2 min.

Starting commit: afacded, the user's E005 re-run, which also committed
`scripts/training_plots.py` and E005's `monitor` argument. The working tree
held this record, `splits/g1_v1.json`, `scripts/make_splits_g1.py`, D13,
the script and E008's uncommitted files.

Change: none from the frozen design. The split file was written by
`scripts/make_splits_g1.py` before training and reproduced every frozen
count. A smoke run (one seed, 3 epochs, validation storms) passed every
check in 1.7 min. It showed that 4 of the 30 validation events lie wholly
inside test windows, which take precedence, so they are held out as test;
validation resamples over 26 events. All 58 test events are resampling
units.

Dev check lines:

```
  foF2     max relative error 2.49e-15     (python -m iricoeff.basis, 2026-11-18)
check E004 storm rung 0 foF2: median 1.499 against 1.499 -> match
check E004 storm rung 2 foF2: median 1.480 against 1.480 -> match
check G1 split events: {'events': 175, 'train': 87, 'val': 30, 'test': 58} against {'events': 175, 'train': 87, 'val': 30, 'test': 58}, peaks recomputed from Kp equal -> match
check G1 split hours: {'train': 76178, 'val': 2865, 'test': 5626, 'gap': 11763} against {'train': 76178, 'val': 2865, 'test': 5626, 'gap': 11763} -> match
G1 train: 76178 hours, 186 dropped for missing inputs or PyIRI
G1 D6 scale, PyIRI residual SD over train cells: foF2 1.161, hmF2 34.160
VAL arm D: best validation loss by seed 1.8056, 1.8043, 1.8021; best epoch 14, 25, 13
VAL arm NG: best validation loss by seed 2.1210, 2.1115, 2.1173; best epoch 16, 10, 7
G1 STORMS foF2 seed 0: 49 stations; rung 0 median 1.190 MHz; D median 0.956, share +0.310 [+0.212, +0.391] over 58 storms, reduction 0.208 MHz; NG median 1.056, share +0.179 [+0.091, +0.260] over 58 storms, reduction 0.126 MHz; D beats NG at 49, median share_D - share_NG +0.124
G1 STORMS foF2 seed 1: 49 stations; rung 0 median 1.190 MHz; D median 0.945, share +0.334 [+0.272, +0.396] over 58 storms, reduction 0.245 MHz; NG median 1.065, share +0.185 [+0.103, +0.267] over 58 storms, reduction 0.126 MHz; D beats NG at 48, median share_D - share_NG +0.144
G1 STORMS foF2 seed 2: 49 stations; rung 0 median 1.190 MHz; D median 0.937, share +0.324 [+0.243, +0.403] over 58 storms, reduction 0.238 MHz; NG median 1.042, share +0.189 [+0.117, +0.269] over 58 storms, reduction 0.130 MHz; D beats NG at 48, median share_D - share_NG +0.136
RULE foF2 seed 0: D median 0.956 vs rung 0 1.190, beats rung 0 at 49 of 49 (need 31) -> pass; vs rung 2 median 1.141, beats it at 49; beats rung 1 at 49, rung 3 at 49
RULE foF2 seed 1: D median 0.945 vs rung 0 1.190, beats rung 0 at 49 of 49 (need 31) -> pass; vs rung 2 median 1.141, beats it at 49; beats rung 1 at 49, rung 3 at 49
RULE foF2 seed 2: D median 0.937 vs rung 0 1.190, beats rung 0 at 49 of 49 (need 31) -> pass; vs rung 2 median 1.141, beats it at 49; beats rung 1 at 49, rung 3 at 48
HYPOTHESIS foF2: 3 of 3 seeds pass -> holds; E005's rule against rung 2 passes in 3 of 3
SECONDARY hmF2: 3 of 3 seeds pass -> holds; E005's rule against rung 2 passes in 3 of 3
```

hmF2, seeds 0, 1, 2: rung 0 median 33.95 km; D 28.84, 28.70, 28.54 km,
share 0.22, 0.23, 0.22, beating rung 0 at 48, 47 and 48 of 48 and rung 3 at
42, 41 and 40; NG share 0.11.

The two storm networks side by side, foF2, for observation only. They
differ in training hours (76,178 against 93,299) as well as in what counts
as a storm, so this table is not a comparison.

| Storm network | Held-out storms | Stations | PyIRI | All drivers | Share | F10.7 and doy share | Beats PyIRI at |
|---|---|---|---|---|---|---|---|
| G1 (E009) | 58 | 49 | 1.190 MHz | 0.937 to 0.956 | 0.31 to 0.33 | 0.18 to 0.19 | 49 of 49 |
| Dst (E008) | 8 | 47 | 1.499 MHz | 1.169 to 1.179 | 0.32 to 0.35 | 0.08 to 0.14 | 45 or 46 of 47 |

Figures: `E009_g1_storms.png`, by `scripts/e009_figure.py`, one dot per
station, PyIRI's RMSE against each network's, with the Dst network in its
own panels; its counts use each station's median over seeds, so they can
differ by one from the per-seed counts above. Training curves in
`training/E009_D.png` and `training/E009_NG.png`.

Training curves: both arms learn most of their skill in the first epoch. The
all-drivers network keeps improving slowly on validation to epochs 13 to 25,
later than E008's Dst network (6 to 10), and its test loss tracks validation
closely throughout, with no late rise. The F10.7 and day-of-year network
flattens after epoch 1 at about 2.12, down from PyIRI's 2.5, and shows none
of the test-loss rise that arm had on E008's year split; its validation and
test curves overlap.

Decision: the hypothesis holds, 3 of 3 seeds. A network trained with G1
events held out improves on PyIRI during those held-out G1 storms at every
one of the 49 stations in every seed, median 0.94 to 0.96 MHz against 1.19,
removing 0.31 to 0.33 of PyIRI's foF2 error. It also beats every offset rung
at 48 or 49 stations. hmF2 holds too, at 47 or 48 of 48.

The geomagnetic indices matter in G1 storms as well: without Kp, Dst and
AE the network removes 0.18 to 0.19 of PyIRI's foF2 error, and the
all-drivers network beats it at 48 or 49 stations. Unlike the Dst network's
F10.7-only arm, whose interval reached below zero, this one stays above
zero (0.09 to 0.27 over 58 storms).

Each storm network does well in its own field: about a third of PyIRI's
foF2 error removed on held-out storms, by either definition. Next: E010,
transfer to held-out stations, still needs the user's three choices.

Not verified, after the run:

- Whether the G1 network does as well in quiet time. Its test set is storm
  windows only.
- How much of the G1 result comes from the test events that are also Dst
  storms. 763 test hours lie in Dst windows; they were not read out apart.
- Why the G1 all-drivers network stops later than the Dst one. The larger
  validation set, 2,865 hours against 485, is the likely reason.
