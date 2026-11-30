# E011: driver history during storms

Pre-registration, drafted 2026-11-30 before any E011 code exists or any E011
network is trained. The user asked for it on 2026-11-30 and said to run it,
so it freezes when the smoke run passes, before the full run. A change to
anything below after that is a new experiment.

Serves: E3, the driver-history rungs, on the storm split. It answers E007's
open item: E007 swept the window on the year split, whose test years hold 1
storm, and wrote that "the storm split is where to look". D12 then fixed a
1-day window for every network from E008 on. This record asks whether that
window is too short during storms.

Hypothesis: during storms, history beyond one day adds skill. On the 58
held-out G1 storms of `splits/g1_v1.json` (D13, D14), the 3-day network
(W3) beats the 1-day network (W1, D12's window) on foF2 RMSE at
significantly more than half of the scored stations. Refuted if W3 beats W1
at half of them or fewer.

Why it might fail: on the year split, days 2 and 3 added little and not
consistently (E007's foF2 year test: W3 beat W1 at 21, 44 and 42 of 49
stations by seed). Dst carries its own memory of the ring
current, so a 1-day window may already see what the storm did. A G1 window
runs from 24 h before the peak to 72 h after, so a third of each window
needs at most a day of history to see the storm start.

Why it might hold: the ionosphere's storm response, especially the negative
phase of foF2 from thermospheric composition change, lasts one to several
days after the main phase. In the recovery hours, 24 to 72 h after the peak,
a 1-day window no longer sees the main phase.

Frozen 2026-11-30 after the smoke run passed every sanity check, before the
full run. The smoke run trained one seed per arm for 3 epochs and read out
on the validation storms only. Its readout code crashed once on a printing
bug, fixed before freezing; nothing in this protocol changed.

## Fixed before running

Everything is as E009's arm D (the G1 split, its standardization rows,
E005's model, loss (D6), optimizer, batch, epochs, patience, early stopping
on the 30 validation storms with epoch 0 a candidate, seeds 0, 1 and 2),
except the driver window, which varies as E007's arms:

| Arm | Window | F10.7 daily | Kp blocks | Dst hours | log(1 + AE) hours | Inputs |
|---|---|---|---|---|---|---|
| W3 | 3 days | 4 | 24 | 72 | 72 | 175 |
| W2 | 2 days | 3 | 16 | 48 | 48 | 118 |
| W1 | 1 day, D12 | 2 | 8 | 24 | 24 | 61 |
| W0 | latest only | 1 | 1 | 1 | 1 | 7 |

Each count includes the trailing 81-day F10.7 mean (1) and day-of-year (2).
12 networks in all. The script imports E005's, E007's, E008's and E009's
functions rather than copying them.

As E007, so that the arms differ only in what the network sees:

- Every arm trains and scores on the same hours: those with all 175 inputs
  and a PyIRI prediction. E009 required only D12's 61, so a few hours near
  driver gaps that E009 used are dropped here. The smoke run counted them:
  96 of 76,178 train hours, and no validation or test hours.
- Every arm uses one standardization: a mean and SD per index over this
  split's train hours and all 72 h of lags, so a value maps to the same
  input in every arm. E009 standardized over 24 h of lags.
- So W1 is not a bit-for-bit repeat of E009's arm D. Its foF2 medians are
  printed beside E009's 0.956, 0.945 and 0.937 MHz, as a check that is
  reported and does not stop the run.

Scoring: held-out G1 test hours, RMSE per station, a station scored with at
least 50 hours (E004's storm minimum), medians across stations, never a
pooled RMSE. share_X = 1 - (RMSE_X / RMSE_rung0)^2 per station, then the
median.

Decision rule, foF2, all test hours, applied once:

- Holds: in at least 2 of 3 seeds, W3 beats W1 at k or more of n scored
  stations, k from E005's one-sided sign test (31 at n = 49).
- Refuted: in at least 2 of 3 seeds, W3 beats W1 at n / 2 stations or
  fewer.
- Otherwise inconclusive.

What it changes. If it holds, the next action is a proposal to the user to
revisit D12 for storm-time and final networks; this record decides nothing
about D12 by itself. If it is refuted or inconclusive, D12 stands for storms
too, and the final model keeps the 1-day window.

Reported, not deciding:

- Paired counts between every pair of arms, in particular W1 against W0
  (does any history help in storms; E007 found it does on the year split)
  and W2 against W1.
- share_X for every arm and seed, with 95% intervals from 1,000 resamples
  of the 58 test events (E008's boot_share), and the median over stations
  of share_W3 - share_W1.
- By storm phase, using each test hour's time from the nearest held-out
  peak whose window contains it: before the peak (-24 to 0 h), the first
  day (0 to 24 h), and recovery (24 to 72 h). For each phase, the scored
  stations (50 hours or more in that phase), every arm's median RMSE and
  share, and the paired counts. The recovery phase is where the hypothesis
  says history should matter.
- hmF2 by the same rule and quantities.
- Counts against rungs 0 to 3, fitted on this split's train hours.
- Best validation loss and epoch of every network. If a later record or the
  final model must pick a window, it picks on these validation losses,
  never on this record's test numbers.

Training curves: every network logs its loss over the whole train,
validation and test sets after every epoch, drawn into
`brain/experiments/training/E011_W0.png` to `E011_W3.png` with titles in
plain words. Test loss is for watching the fit only.

Sanity checks, printed before any result; a failure stops the run:

- E005's checks by the shared code: E002's 2015 rung 0, E004's year and
  storm medians, F_SH mode 0.
- E009's checks on the G1 split: 175 events, 87, 30 and 58, peaks
  recomputed from Kp, and the hour counts by label.
- Input counts 175, 118, 61 and 7, and W0's columns are the newest lag of
  each block.
- Each untrained network matches rung 0.

Outputs: `scripts/e011_storm_window.py` writes `data/e011/per_station.csv`,
`data/e011/summary.json`, and each network's curve and model. The figure,
`brain/experiments/E011_storm_window.png` from `scripts/e011_figure.py`,
written after the run, shows foF2 share by arm, overall and by storm phase.

Cost: 12 networks. E009's 6 took about 5 min, so about 10 to 15 min.

Date and model: drafted 2026-11-30, Claude Opus 5.5. Network variant D,
MLP, lmax 8, windows as above.

Starting commit: c3c9f2c, with this record, the script, the renamed latitude
draft and the brain fixes of this session uncommitted.

Not verified, at drafting:

- Windows longer than 3 days. E005's feature builder stops at 72 h, and a
  foF2 negative phase can last longer. A null result here does not rule
  out a longer memory.
- Overlapping G1 windows. A test hour is assigned to the nearest held-out
  peak, so in a run of close events the "recovery" of one is the "before
  peak" of the next.
- The G1 test events include some major Dst storms (763 test hours inside
  Dst windows, E009); they are not separated here.

## Result, run 2026-11-30

Run on Python 3.11.18 and torch 2.14.1, from c3c9f2c with this session's
changes uncommitted, into `data/e011` (1.8 MB with its 12 models).

Outcome: inconclusive. The foF2 hypothesis neither holds nor is refuted:
W3 beats W1 at 30, 20 and 37 of 49 stations, so 1 seed passes (31 needed)
and 1 seed is at half or fewer. Three days of history does not reliably
beat D12's one day during storms. The spread between seeds is as large as
any difference between windows. One day of history does reliably beat the
latest values alone: W1 beats W0 at 40, 43 and 33 of 49.

Dev check lines:

```
foF2     max relative error 3.32e-15          (iricoeff.basis, 2026-11-30)
check G1 split events: {'events': 175, 'train': 87, 'val': 30, 'test': 58} against {'events': 175, 'train': 87, 'val': 30, 'test': 58}, peaks recomputed from Kp equal -> match
check G1 split hours: {'train': 76178, 'val': 2865, 'test': 5626, 'gap': 11763} against {'train': 76178, 'val': 2865, 'test': 5626, 'gap': 11763} -> match
check W0 columns are the newest lag of each block -> match
VAL arm W3: best validation loss by seed 1.8027, 1.8144, 1.7896; best epoch 10, 9, 29
VAL arm W2: best validation loss by seed 1.8046, 1.8074, 1.7992; best epoch 15, 18, 12
VAL arm W1: best validation loss by seed 1.7982, 1.7919, 1.7987; best epoch 14, 24, 7
VAL arm W0: best validation loss by seed 1.9133, 1.9188, 1.9094; best epoch 13, 10, 12
readout hours by phase: all 5626, before 1392, day1 1392, recovery 2842; rows without a containing peak 0
check arm W1 seed 0 foF2 median 0.978 against E009 arm D 0.956 -> differs, reported (hours and standardization differ by design)
check arm W1 seed 1 foF2 median 0.944 against E009 arm D 0.945 -> differs, reported (hours and standardization differ by design)
check arm W1 seed 2 foF2 median 0.964 against E009 arm D 0.937 -> differs, reported (hours and standardization differ by design)
HYPOTHESIS foF2 all: W3 beats W1 at [30, 20, 37] of 49 (need 31) -> inconclusive; W3 beats W0 at [41, 43, 39]; W3 beats W2 at [23, 23, 20]; W2 beats W1 at [32, 17, 39]; W1 beats W0 at [40, 43, 33]
SECONDARY foF2 before: W3 beats W1 at [24, 26, 22] of 49 (need 31) -> refuted; W3 beats W0 at [45, 46, 34]; W3 beats W2 at [11, 23, 12]; W2 beats W1 at [34, 33, 36]; W1 beats W0 at [45, 47, 45]
SECONDARY foF2 day1: W3 beats W1 at [27, 16, 36] of 49 (need 31) -> inconclusive; W3 beats W0 at [27, 41, 40]; W3 beats W2 at [21, 29, 16]; W2 beats W1 at [29, 12, 39]; W1 beats W0 at [27, 39, 30]
SECONDARY foF2 recovery: W3 beats W1 at [29, 20, 35] of 49 (need 31) -> inconclusive; W3 beats W0 at [41, 37, 36]; W3 beats W2 at [34, 25, 26]; W2 beats W1 at [22, 20, 31]; W1 beats W0 at [39, 41, 36]
SECONDARY hmF2 all: W3 beats W1 at [34, 18, 19] of 48 (need 31) -> refuted; W3 beats W0 at [36, 41, 35]; W3 beats W2 at [19, 24, 22]; W2 beats W1 at [36, 16, 22]; W1 beats W0 at [34, 41, 37]
SECONDARY hmF2 before: W3 beats W1 at [20, 24, 14] of 47 (need 30) -> refuted
SECONDARY hmF2 day1: W3 beats W1 at [35, 20, 23] of 47 (need 30) -> refuted
SECONDARY hmF2 recovery: W3 beats W1 at [24, 19, 23] of 47 (need 30) -> refuted
```

Shares, foF2, all test hours (median over 49 stations; 95% intervals over
the 58 events). Rung 0 median 1.190 MHz.

```
SHARE foF2 all seed 0: W3 0.953 share +0.313, W2 0.953 share +0.311, W1 0.978 share +0.315, W0 1.006 share +0.269; median share_W3 - share_W1 +0.003 [W3 +0.201 to +0.406, W2 +0.223 to +0.404, W1 +0.221 to +0.393, W0 +0.212 to +0.330 over 58 storms]
SHARE foF2 all seed 1: W3 0.960 share +0.323, W2 0.956 share +0.305, W1 0.944 share +0.330, W0 1.016 share +0.264; median share_W3 - share_W1 -0.007 [W3 +0.228 to +0.400, W2 +0.234 to +0.395, W1 +0.269 to +0.405, W0 +0.203 to +0.331 over 58 storms]
SHARE foF2 all seed 2: W3 0.944 share +0.337, W2 0.935 share +0.342, W1 0.964 share +0.298, W0 1.013 share +0.274; median share_W3 - share_W1 +0.019 [W3 +0.248 to +0.407, W2 +0.256 to +0.415, W1 +0.203 to +0.390, W0 +0.211 to +0.333 over 58 storms]
```

By phase, foF2, median share by seed (W3; W1; W0):

- Before the peak, rung 0 1.154 MHz: W3 0.355, 0.358, 0.334; W1 0.351,
  0.360, 0.351; W0 0.301, 0.308, 0.301.
- First day, rung 0 1.370 MHz: W3 0.238, 0.268, 0.275; W1 0.265, 0.280,
  0.218; W0 0.215, 0.193, 0.199.
- Recovery, rung 0 1.132 MHz: W3 0.316, 0.320, 0.355; W1 0.336, 0.353,
  0.344; W0 0.284, 0.289, 0.293.

Against the rungs, every arm beats rung 0 at 49 of 49 stations on foF2 in
every seed, and rung 2 (median 1.141 MHz) at 48 or 49.

Reading it:

- The recovery phase, where the hypothesis expected longer history to
  matter, shows no gain from it: W3 beats W1 at 29, 20 and 35, and W1's
  median share is the higher in 2 of 3 seeds.
- The first day after the peak is the hardest phase (PyIRI 1.370 MHz, and
  the networks remove about 0.22 to 0.28 against about 0.35 before the
  peak). It is also where seeds disagree most, and longer windows do not
  settle it.
- Validation loss is lowest for W1 (1.7919 to 1.7987), then W3 and W2 tied
  near 1.80, then W0 at 1.91. Under the rule fixed above, a later pick of
  window on validation loss picks 1 day.
- hmF2 is refuted overall and in every phase: longer history does not help
  hmF2 in storms.
- W1's medians differ from E009's arm D by up to 0.027 MHz in a seed, as
  expected from the changed hours and standardization; across seeds they
  span 0.944 to 0.978 here against 0.937 to 0.956 there.

Decision: D12 stands for storms too. Nothing here supports a window longer
than one day, on foF2 or hmF2, overall or in any storm phase, and
validation loss prefers one day. The final model keeps D12's 61 inputs.
Next, by the user's order: which geomagnetic index carries the storm skill,
then the final model.

Deviations from the pre-registration:

- The full run took 29.9 min, not the 10 to 15 estimated.
- The smoke run's readout crashed once on a printing bug (an extra value
  stored inside a dictionary that E005's print function walks). Fixed
  before freezing; no rule or quantity changed.

Not verified, added after the run:

- Seed variance. Pairwise counts swing by up to 20 stations between seeds
  (W3 against W1 on day 1: 27, 16, 36), so 3 seeds cannot resolve a small
  window effect. More seeds, or averaging seeds into one network, would.
- Whether the first day after the peak is hard because of the storm
  response itself or because of fewer, noisier labels then. Not checked.

Figure: `E011_storm_window.png`, from `scripts/e011_figure.py`. Training
curves: `training/E011_W0.png` to `E011_W3.png`; validation and test track
each other, and early stopping falls between epoch 7 and 29.
