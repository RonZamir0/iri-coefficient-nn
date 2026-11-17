# E007: how much driver history the network needs

Pre-registration, drafted 2026-11-17 before any E007 code exists or any E007
network is trained. E005's record planned this sweep ("later records vary the
window, from the latest value alone to several days"), and the user chose the
four windows after seeing E005 and E006. Frozen 2026-11-17 on the user's
confirmation. A change to anything below is a new experiment.

Serves: E3, the driver-history rungs, for variant D on the year split. It
also bears on E005's open item of whether 175 inputs overfit.

Hypothesis: driver history adds skill beyond the latest values. The 3-day
window (W3, E005's network) beats the latest-value-only network (W0) on foF2
test RMSE at significantly more than half of the scored stations. Refuted if
W3 beats W0 at half of them or fewer.

Why it might fail: E006 found the drivers carry most of the gain, and the
slow ones, daily F10.7 and its 81-day mean, need no hourly history. The year
test holds only 1 storm, and storms are where the ionosphere's delayed
response to Kp, Dst and AE should matter most.

## Fixed before running

Everything is as frozen in E005 except the driver window: the same labels,
PyIRI, split, basis, model, loss, optimizer, early stopping, seeds 0, 1 and
2, baselines and scoring. The script imports E005's functions rather than
copying them.

Arms. Each keeps the latest value of every index and the values of the N days
before it, with the 81-day mean and day-of-year unchanged. Each takes the
first columns of E005's input blocks, whose lags run newest first:

| Arm | N days | F10.7 daily | Kp blocks | Dst hours | log(1 + AE) hours | Inputs |
|---|---|---|---|---|---|---|
| W3 | 3 | 4 | 24 | 72 | 72 | 175 |
| W2 | 2 | 3 | 16 | 48 | 48 | 118 |
| W1 | 1 | 2 | 8 | 24 | 24 | 61 |
| W0 | latest only | 1 | 1 | 1 | 1 | 7 |

Each count includes the 81-day mean (1) and day-of-year (2). W0's inputs are
the latest daily F10.7 (day d*), the last completed Kp block (row b0), and
Dst and AE at row H - 1, exactly as E005 defines them.

- Every arm trains and scores on E005's hours: those with all 175 inputs and a
  PyIRI prediction. Shorter windows have their inputs on more hours but use
  the same ones, so the arms differ only in what the network sees.
- Every arm uses E005's standardization: one mean and SD per index over
  train hours and all 72 h of lags, so a given value maps to the same input
  in every arm.
- W3 is trained again here. Its per-seed foF2 test medians are compared with
  E005's 0.851, 0.839 and 0.852 MHz; E006 reproduced them exactly.

Quantities, foF2, year test, all test hours, stations with at least 100 test
hours:

- share_X: the median over stations of 1 - (RMSE_X / RMSE_rung0)^2, as in
  E006.
- R_0 = share_W0 / share_W3, within a seed, then the median of the 3 seeds.
  It is the part of the 3-day network's gain the latest values keep.

Decision rule, applied once:

- Holds: in at least 2 of 3 seeds, W3 beats W0 at k or more of n scored
  stations, k from E005's one-sided sign test (31 at n = 49).
- Refuted: in at least 2 of 3 seeds, W3 beats W0 at n / 2 stations or fewer.
- Otherwise inconclusive.

Reported, not deciding:

- R_0, and share_X for every arm and seed.
- Paired counts between neighbouring windows, W3 against W2, W2 against W1 and
  W1 against W0, to see where history stops helping.
- E005's rule applied to W0, W1 and W2 against rung 2.
- Each test year alone, and hmF2 by the same quantities.
- The best validation loss of each arm and seed. If a later record must pick
  one window, it picks on these validation losses, never on this record's
  test numbers.

Sanity checks, printed before any result:

- E005's checks, repeated by the shared loader: E002's 2015 rung 0, E004's
  year medians, F_SH mode 0, and the untrained network for every arm.
- The input counts are 175, 118, 61 and 7, by group as in the table, and each
  arm's columns are the newest lags of E005's blocks.
- W3 reproduces E005's per-seed foF2 medians. A mismatch is reported and
  this run's W3 is used.

Outputs: `scripts/e007_driver_window.py` writes `data/e007/per_station.csv`,
`data/e007/summary.json`, and each arm and seed's training curve and model.
The figure is `brain/experiments/E007_driver_window.png`, from
`scripts/e007_figure.py`: per-station share of PyIRI's foF2 and hmF2 MSE removed
against window length, with the median over stations.

Date and model: drafted 2026-11-17, Claude Opus 5.5. Network variant D, MLP,
lmax 8, driver window swept from the latest value to 72 h.

Starting commit: dcfab68, with this record frozen and the script uncommitted
in the working tree. The script ran unchanged from its smoke run.

Run: 2026-11-17 11:22 MST, Claude Opus 5.5, Apple M1 Pro CPU, Python 3.11.18,
torch 2.14.1. `PYTHONPATH=src python3 scripts/e007_driver_window.py --out
data/e007`, log in `data/e007/run.log`. Total 7.1 min.

Change: none from the frozen design. Before the full run, a smoke run (one
seed, 3 epochs per arm) read out on the 2017 validation hours to test the
code. No test hour was read before the full run. Best epochs: W3 21, 7, 13;
W2 12, 11, 9; W1 11, 11, 7; W0 4, 7, 5.

Dev check lines:

```
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check 2015 rung 0 hmF2: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
check E004 year rung 0 foF2: median 1.094 against 1.094 -> match
check E004 year rung 2 foF2: median 1.060 against 1.060 -> match
check E004 year rung 0 hmF2: median 30.559 against 30.559 -> match
check E004 year rung 2 hmF2: median 30.090 against 30.090 -> match
check F_SH mode 0: max |value - 1| 0.00e+00
check arm W3 inputs: 175 against 175 -> match; groups f107 4, f107_81 1, kp 24, dst 72, log1p_ae 72, doy 2
check arm W2 inputs: 118 against 118 -> match; groups f107 3, f107_81 1, kp 16, dst 48, log1p_ae 48, doy 2
check arm W1 inputs: 61 against 61 -> match; groups f107 2, f107_81 1, kp 8, dst 24, log1p_ae 24, doy 2
check arm W0 inputs: 7 against 7 -> match; groups f107 1, f107_81 1, kp 1, dst 1, log1p_ae 1, doy 2
check W0 columns are the newest lag of each block -> match
check untrained arm W0: max |correction| on test hours 0.00e+00
VAL arm W3: best validation loss by seed 1.5130, 1.5030, 1.5001
VAL arm W2: best validation loss by seed 1.5090, 1.5056, 1.5059
VAL arm W1: best validation loss by seed 1.5221, 1.5229, 1.5214
VAL arm W0: best validation loss by seed 1.5759, 1.5770, 1.5731
check arm W3 seed 0 foF2 median 0.851 against E005 0.851 -> match
check arm W3 seed 1 foF2 median 0.839 against E005 0.839 -> match
check arm W3 seed 2 foF2 median 0.852 against E005 0.852 -> match
SHARE foF2 all seed 0: W3 0.367, W2 0.379, W1 0.370, W0 0.276; R_0 0.753; W3 beats W0 at 41, W3 beats W2 at 16, W2 beats W1 at 28, W1 beats W0 at 45 of 49
SHARE foF2 all seed 1: W3 0.387, W2 0.365, W1 0.350, W0 0.283; R_0 0.730; W3 beats W0 at 47, W3 beats W2 at 33, W2 beats W1 at 35, W1 beats W0 at 45 of 49
SHARE foF2 all seed 2: W3 0.376, W2 0.376, W1 0.352, W0 0.281; R_0 0.746; W3 beats W0 at 46, W3 beats W2 at 32, W2 beats W1 at 39, W1 beats W0 at 44 of 49
HYPOTHESIS foF2 all: W3 beats W0 at [41, 47, 46] of 49 (need 31) -> holds; R_0 0.746 (median of seeds); W3 beats W2 at [16, 33, 32]; W2 beats W1 at [28, 35, 39]; W1 beats W0 at [45, 45, 44]
SECONDARY foF2 2014: W3 beats W0 at [33, 39, 39] of 45 (need 29) -> holds; R_0 0.691 (median of seeds); W3 beats W2 at [15, 33, 26]; W2 beats W1 at [24, 33, 32]; W1 beats W0 at [41, 35, 38]
SECONDARY foF2 2019: W3 beats W0 at [33, 39, 40] of 46 (need 30) -> holds; R_0 0.839 (median of seeds); W3 beats W2 at [21, 26, 28]; W2 beats W1 at [33, 32, 37]; W1 beats W0 at [36, 42, 32]
E005 RULE foF2 arm W2 vs rung 2: 3 of 3 seeds pass -> holds
E005 RULE foF2 arm W1 vs rung 2: 3 of 3 seeds pass -> holds
E005 RULE foF2 arm W0 vs rung 2: 3 of 3 seeds pass -> holds
SECONDARY hmF2 all: W3 beats W0 at [39, 36, 36] of 47 (need 30) -> holds; R_0 0.686 (median of seeds); W3 beats W2 at [24, 31, 27]; W2 beats W1 at [23, 26, 32]; W1 beats W0 at [42, 37, 36]
SECONDARY hmF2 2014: W3 beats W0 at [22, 26, 26] of 33 (need 22) -> holds; R_0 0.878 (median of seeds); W3 beats W2 at [21, 20, 19]; W2 beats W1 at [12, 21, 21]; W1 beats W0 at [29, 22, 22]
SECONDARY hmF2 2019: W3 beats W0 at [36, 29, 29] of 44 (need 28) -> holds; R_0 0.710 (median of seeds); W3 beats W2 at [20, 27, 24]; W2 beats W1 at [28, 21, 29]; W1 beats W0 at [37, 26, 27]
E005 RULE hmF2 arm W2 vs rung 2: 3 of 3 seeds pass -> holds
E005 RULE hmF2 arm W1 vs rung 2: 3 of 3 seeds pass -> holds
E005 RULE hmF2 arm W0 vs rung 2: 3 of 3 seeds pass -> holds
```

foF2 test medians, seeds 0, 1, 2, against rung 2's 1.060 MHz and rung 3's
1.021: W3 0.851, 0.839, 0.852; W2 0.858, 0.854, 0.853; W1 0.847, 0.853,
0.854; W0 0.891, 0.868, 0.885 MHz. W0 beats rung 3 at 43 of 49 in every seed.

Figure: `E007_driver_window.png`, by `scripts/e007_figure.py`. Each station's
share is the median of its 3 seeds, so the medians drawn there, 0.28, 0.36,
0.38 and 0.38 on foF2, are not the per-seed shares the rule uses.

Decision: the hypothesis holds, 3 of 3 seeds. Driver history adds skill: the
3-day network beats the latest-value network at 41, 47 and 46 of 49 stations.
The latest values alone still keep R_0 = 0.75 of the 3-day gain, and alone
they beat rung 2 at 45 or 46 stations and rung 3 at 43.

The first day of history brings almost all of the rest. W1 beats W0 at 44 or
45 of 49 stations in every seed, and the foF2 shares of W1, W2 and W3 sit
within 0.04 of each other, 0.350 to 0.387. Days 2 and 3 are not consistent:
W2 beats W1 at 28, 35 and 39, and W3 beats W2 at 16, 33 and 32, so seed 0
goes the other way in both. These counts are reported, not tested. The
validation losses agree: W0 1.576, W1 1.522, W2 1.506 and W3 1.503 at the
median seed, so W2 and W3 tie and W1 is close.

History matters more in 2014, the high-flux year: there R_0 is 0.69, against
0.84 in 2019. On hmF2 the 2014 pattern reverses, at 0.88, but with only 33
stations and wide seed spread.

For later records the window stays at 3 days. The validation losses do not
separate W2 from W3, and nothing here argues for a change. E008, transfer to
held-out stations, keeps E005's inputs unchanged.

Addendum, 2026-11-17, after the record: the user decided D12, a 1-day window
(W1, 61 inputs) for networks from E008 on. That replaces the paragraph above.
D12 states the cost: 1 day gives up a little against 3 days, on test and on
validation.

Not verified, after the run:

- Whether history matters more in storms. The year test has 1 storm; the
  storm split is where to look.
- Which index's history carries the gain. F10.7 history (days) and the
  geomagnetic history (hours) shrank together.
- Whether W0's loss is information or capacity. With 7 inputs it also has far
  fewer weights. The best epochs also come earlier for W0, 4 to 7, which
  fits a simpler function but does not separate the two.

Not verified, at drafting:

- Storm-time value of history. The year test holds 1 storm, so a null result
  here does not mean history is useless in storms. A storm-split readout is a
  separate record.
- Input width changes with the window, from 175 x 64 to 7 x 64 first-layer
  weights, so a gain or loss mixes information with capacity and
  overfitting. The hidden layers are unchanged.
- F10.7 history and geomagnetic history shrink together, so this record cannot
  say which one's history matters.
