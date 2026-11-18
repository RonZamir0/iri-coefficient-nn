# E008: driver skill in quiet time, G1 storms and Dst storms

Pre-registration, drafted 2026-11-18 before any E008 code exists or any E008
network is trained. Frozen 2026-11-18 on the user's confirmation, with the
NG arm kept and v1's window shape. A change to anything below is a new
experiment. Before drafting, the activity
classes were counted from Kp and Dst only, with no labels or results; those
counts are quoted below. The station-transfer draft moves to E009 (later E010, when E009 went to the
G1 storm network), since
records are numbered in run order.

Serves: E3's storm-against-quiet readout, and the objective's "error against
Kp bin as two curves", for variant D. Asked by the user: how much does a
network with drivers improve on PyIRI during G1 storms, during Dst storms and
in quiet time?

Hypotheses, foF2, arm D:

- H1, year split: the network removes a larger share of PyIRI's error in G1
  storm windows than in quiet hours, at the same station. Refuted if the
  share is larger in quiet hours.
- H2, storm split: the network beats PyIRI during the 8 test storms with Dst
  at or below -100 nT. Refuted if it does so at half the scored stations or
  fewer.

Why they might fail: PyIRI has no geomagnetic input, so storms are where its
error is largest (E004: rung 0 storm median 1.499 MHz against 1.094 on the
year test) and where drivers should help most. But storm hours are a small
part of training, the ionosphere's storm response changes sign with
latitude and local time, and lmax 8 cannot draw sharp structure. E004 also
found a station's quiet-time offset is a worse guess during storms than a
global one.

## Activity classes

- G1 event: a run of 3-hour blocks with Kp of 5 or more (NOAA G1 and up;
  5- excluded), its peak the first hour of the run's highest block. Peaks
  within 72 h merge into the higher one, as v1 merges Dst minima. 175
  events in 2010 to 2020.
- G1 window: 24 h before an event's peak to 72 h after, the same shape as
  v1's Dst windows.
- Dst storm window: v1's 26 storms (D10), unchanged.
- Quiet: outside every G1 window and Kp below 5 at that hour. Merging
  leaves 60 hours with Kp of 5 or more outside every window; they belong to
  no class.
- Classes come from the hour's own Kp and Dst. They are not network inputs,
  so D11 does not apply to them.

Dst windows sit almost entirely inside G1 windows, 2,390 of 2,522 hours, so
the Dst class is a subset of G1 rather than a separate regime.

Counts from the drivers, test hours:

| Split | Test hours | G1 window | Dst window | Outside G1 windows |
|---|---|---|---|---|
| Year (2014, 2019) | 17,520 | 1,999 (21 events) | 97 (1 storm) | 15,521 |
| Storm (8 storms) | 776 | 752 | 776 | 24 |

So the year split can compare G1 with quiet but holds only 1 Dst storm, and
the storm split holds the 8 Dst storms but almost no quiet time. Each class
is read out where it has data.

## Fixed before running

Everything is as frozen in E005 except the inputs, which follow D12, and
the second split. The script imports E005's functions: the same labels,
bounds, PyIRI (D1), basis at lmax 8, model, loss (D6), optimizer, batch,
epochs, patience, early stopping with epoch 0 a candidate, seeds 0, 1 and
2, and per-station RMSE.

Arms, both trained on both splits, 3 seeds each, 12 networks:

- D: D12's 61 inputs, E007's W1.
- NG, no geomagnetic indices: daily F10.7 for d* and d* - 1, the trailing
  81-day mean and day-of-year, 5 inputs. It is the same network without
  Kp, Dst and AE, so D against NG is what the geomagnetic indices add.

Hours: those with all 61 inputs and a PyIRI prediction, the same for both
arms, with the count reported. Standardization is E005's rule on these
columns, over each split's own train hours.

Splits, from `splits/v1.json` (D10):

- Year: train the 8 train years, early-stop on 2017, test 2014 and 2019.
- Storm: train all hours outside the 13 held-out storm windows and their
  72 h gaps, early-stop on the 5 validation storms (485 hours), test on the
  8 test storms.

Baselines: rungs 0 to 3 as E004, fitted on each split's train hours over
all classes, scored on the same station-hours as the networks.

Quantities, per station and class: RMSE, and share_X = 1 - (RMSE_X /
RMSE_rung0)^2 on that class's hours. Medians across scored stations, never a
pooled RMSE. A station is scored in a class with at least 100 hours on the
year split and 50 on the storm split, as E004.

Decision rules, foF2, arm D, each applied once:

- H1, year split. Per seed, count the stations where share_D in G1 windows
  exceeds share_D in quiet hours, over stations scored in both. k is E005's
  one-sided sign test at that n.
  - Larger in storms: the count is k or more in at least 2 of 3 seeds.
  - Larger in quiet: the count is n - k or fewer in at least 2 of 3 seeds.
  - Otherwise no significant difference.
- H2, storm split. A seed passes if D's median RMSE is below rung 0's and D
  beats rung 0 at k or more of n scored stations. Holds if at least 2 of 3
  seeds pass; refuted if at least 2 of 3 beat rung 0 at n / 2 or fewer;
  otherwise inconclusive.

Reported, not deciding:

- Every class's median share and median RMSE for D, NG and rungs 0 to 3,
  and the absolute RMSE reduction in MHz and km, since PyIRI's error is
  larger in storms and an equal share is a larger absolute gain.
- D against NG in each class: stations where D beats NG and the median
  share_D - share_NG. The expectation is a larger gap in storms.
- D against rung 2 on the storm split by E005's rule, and against rungs 1
  and 3, since E004 found rung 2 weakest there.
- 95% intervals for class medians from 1,000 resamples: of events for G1
  windows (21) and Dst storms (8), and of calendar months (24) for quiet.
- The year split's single Dst storm, 2014-02-19, described only.
- hmF2 by the same rules, and each test year alone.
- Best validation loss and best epoch of each network.

Sanity checks, printed before any result; a failure stops the run unless
marked reported:

- E005's checks by the shared code: E002's 2015 rung 0, E004's year
  medians for rungs 0 and 2, F_SH mode 0, and each untrained network
  matching rung 0 to 1e-6.
- E004's storm-split medians on its station-hours: rung 0 foF2 1.499 MHz
  and hmF2 40.195 km, rung 2 foF2 1.480 and hmF2 39.824.
- Input counts 61 and 5, by group, the newest lags of E005's blocks.
- The class counts above: 175 G1 events, and the test-hour counts in the
  table.

Training curves, by the user's standing request: every network logs the D6
loss over its whole train, validation and test sets after every epoch, and
the script draws them into `brain/experiments/training/` with
`scripts/training_plots.py`. The test loss is for watching the fit only. It
plays no part in training, early stopping or any rule above. A smoke run
logs no test loss.

Outputs: `scripts/e008_activity_classes.py` writes
`data/e008/per_station.csv` (split, seed, arm, class, station, parameter,
years, model, n, RMSE, bias), `data/e008/summary.json`, and each network's
curve and model. The figure is `brain/experiments/E008_activity_classes.png`
from `scripts/e008_figure.py`: median share of PyIRI's MSE removed by class
for D, NG and rung 3, with intervals, foF2 and hmF2.

Cost: 12 networks. Storm-split networks train on about 93,000 hours against
70,000, so about 20 min in all.

Date and model: drafted 2026-11-18, Claude Opus 5.5. Network variant D,
MLP, lmax 8, D12's 1-day window.

Starting commit: da82c31, with OMNI2 notes and drafts uncommitted.

Not verified, at drafting:

- The classes mix two definitions: G1 windows are set by Kp, Dst windows by
  Dst, and a Kp peak comes earlier in a storm than the Dst minimum.
- Year and storm classes are read from different networks, trained on
  different hours. H1 compares classes within one network; G1 against Dst
  across networks is described, not tested.
- Early stopping on the storm split rests on 485 hours from 5 storms
  (open question 3), so it may be noisy.
- A G1 window's first 24 h are before the peak and often quiet. The window
  shape follows v1 for comparability, not because it fits Kp events.
- The year test's G1 events are 11 in 2014 and 10 in 2019, so a G1 result
  mixes solar maximum and minimum.

## Run

Run: 2026-11-18 16:05 MST, Claude Opus 5.5, Apple M3 CPU, Python 3.13.5,
torch 2.14.0 (E005 to E007 ran on Python 3.11.18 and torch 2.14.1).
`PYTHONPATH=src python3 scripts/e008_activity_classes.py --out data/e008`,
log in `data/e008/run.log`. Total 8.0 min, against about 20 estimated.

Starting commit: 6ab5a33, not the drafted da82c31. A collaborator committed
the E001 to E007 outputs while this record was drafted; that commit adds
only files under `data/`. The working tree also held this session's
uncommitted changes: this record, the script, `scripts/training_plots.py`,
the optional `monitor` and `min_n` arguments in `e005_first_network.py`,
and the OMNI2 notes. A parallel session later edited E005's `main()`, after
this run had imported the file.

Change: none from the frozen design. A smoke run (one seed, 3 epochs,
validation hours) passed every check and ran 1.9 min.

Deviation: the year split's single Dst storm, 2014-02-19, has 97 test hours,
below the year split's 100-hour minimum, so no station is scored in that
class and it cannot be described. The pre-registration did not foresee
this. Dst storms are read only from the storm split.

Dev check lines:

```
  foF2     max relative error 2.49e-15     (python -m iricoeff.basis, 2026-11-18)
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check 2015 rung 0 hmF2: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
check E004 year rung 0 foF2: median 1.094 against 1.094 -> match
check E004 year rung 2 foF2: median 1.060 against 1.060 -> match
check E004 storm rung 0 foF2: median 1.499 against 1.499 -> match
check E004 storm rung 2 foF2: median 1.480 against 1.480 -> match
check E004 storm rung 0 hmF2: median 40.195 against 40.195 -> match
check E004 storm rung 2 hmF2: median 39.824 against 39.824 -> match
check G1 events 2010 to 2020: 175 against 175 -> match; Dst windows inside G1 windows 2390 of 2522 hours; hours with Kp >= 5 in no class 60
check year test classes (hours, G1, G1 peaks, Dst, outside G1): (17520, 1999, 21, 97, 15521) against (17520, 1999, 21, 97, 15521) -> match
check storm test classes (hours, G1, G1 peaks, Dst, outside G1): (776, 752, 8, 776, 24) against (776, 752, 8, 776, 24) -> match
check arm D inputs: 61 against 61 -> match; groups f107 2, f107_81 1, kp 8, dst 24, log1p_ae 24, doy 2
check arm NG inputs: 5 against 5 -> match; groups f107 2, f107_81 1, doy 2
year train: 69720 hours, 207 dropped for missing inputs or PyIRI
storm train: 93299 hours, 207 dropped for missing inputs or PyIRI
VAL year arm D: best validation loss by seed 1.5211, 1.5200, 1.5267; best epoch 7, 13, 8
VAL year arm NG: best validation loss by seed 1.6368, 1.6359, 1.6351; best epoch 4, 5, 2
VAL storm arm D: best validation loss by seed 1.8934, 1.9359, 1.9023; best epoch 6, 10, 7
VAL storm arm NG: best validation loss by seed 2.2889, 2.3140, 2.2989; best epoch 2, 3, 2
HYPOTHESIS H1 foF2 arm D: share in G1 windows exceeds share in quiet hours at [25, 19, 22] of 48 stations (need 31, or 17 or fewer for quiet) -> no significant difference
SECONDARY H1 foF2 arm NG: share in G1 windows exceeds share in quiet hours at [21, 18, 16] of 48 stations (need 31, or 17 or fewer for quiet) -> no significant difference
SECONDARY H1 hmF2 arm D: share in G1 windows exceeds share in quiet hours at [32, 28, 30] of 44 stations (need 28, or 16 or fewer for quiet) -> larger in storms
SECONDARY H1 hmF2 arm NG: share in G1 windows exceeds share in quiet hours at [26, 27, 24] of 44 stations (need 28, or 16 or fewer for quiet) -> no significant difference
RULE H2 foF2 seed 0: D median 1.179 vs rung 0 1.499, beats rung 0 at 46 of 47 (need 30) -> pass; vs rung 2 median 1.480, beats it at 46; beats rung 1 at 46, rung 3 at 44
RULE H2 foF2 seed 1: D median 1.176 vs rung 0 1.499, beats rung 0 at 45 of 47 (need 30) -> pass; vs rung 2 median 1.480, beats it at 44; beats rung 1 at 45, rung 3 at 43
RULE H2 foF2 seed 2: D median 1.169 vs rung 0 1.499, beats rung 0 at 46 of 47 (need 30) -> pass; vs rung 2 median 1.480, beats it at 46; beats rung 1 at 45, rung 3 at 44
HYPOTHESIS H2 foF2: 3 of 3 seeds pass -> holds; E005's rule against rung 2 passes in 3 of 3
SECONDARY H2 hmF2: 3 of 3 seeds pass -> holds; E005's rule against rung 2 passes in 3 of 3
```

Class summaries, arm D then NG, median over stations, seeds 0, 1, 2, from
the CLASS lines of the log. Share is of rung 0's MSE; reduction is rung 0's
RMSE minus the arm's, at the median station.

| Class | Split | Stations | Rung 0 | D share | D reduction | NG share | D minus NG |
|---|---|---|---|---|---|---|---|
| foF2 quiet | year | 49 | 1.096 MHz | 0.33, 0.35, 0.35 | 0.21 to 0.22 MHz | 0.22, 0.23, 0.29 | +0.05 to +0.10 |
| foF2 G1 | year | 48 | 1.173 MHz | 0.35, 0.35, 0.35 | 0.22 to 0.23 MHz | 0.22, 0.20, 0.27 | +0.06 to +0.10 |
| foF2 Dst | storm | 47 | 1.499 MHz | 0.34, 0.32, 0.35 | 0.25 to 0.27 MHz | 0.14, 0.08, 0.12 | +0.22 to +0.28 |
| hmF2 quiet | year | 47 | 30.07 km | 0.12, 0.13, 0.13 | 2.1 to 2.4 km | 0.08 | +0.04 to +0.06 |
| hmF2 G1 | year | 44 | 32.25 km | 0.17, 0.18, 0.17 | 3.0 to 3.1 km | 0.09 to 0.10 | +0.08 to +0.09 |
| hmF2 Dst | storm | 37 | 40.20 km | 0.29, 0.32, 0.30 | 6.4 to 6.6 km | 0.13 to 0.15 | +0.14 to +0.15 |

95% intervals at seed 0, from 1,000 resamples: foF2 D quiet 0.28 to 0.39
over 24 months, G1 0.22 to 0.43 over 21 events, Dst 0.25 to 0.42 over 8
storms; foF2 NG Dst -0.08 to 0.29. D beats NG at 40 to 46 stations in every
class and seed. On the storm split D also beats rung 3 at 43 or 44 of 47.

Figures: `E008_activity_classes.png`, by `scripts/e008_figure.py`, and the
training curves in `training/E008_{year,storm}_{D,NG}.png`, drawn by the
script itself.

Training curves: every network gains almost all its skill in the first 1 or
2 epochs. After that, train loss keeps falling while validation stays flat
or rises slowly, and early stopping keeps epochs 2 to 13. Test loss starts
higher than validation (PyIRI alone: 2.37 on the year test against 2.03 on
2017) and drops by about as much. One pattern stands out: for arm NG on the
year split, test loss rises steeply after its best epoch, from about 1.95 to
2.3 to 2.8 by epoch 25, while validation rises only slightly. Early stopping
caught it, so the scored NG networks are not affected.

Decision: H1 shows no significant difference on foF2. The driver network
removes the same share of PyIRI's foF2 error, about 0.35, in G1 storm
windows as in quiet hours, and the counts sit near half (25, 19, 22 of 48).
PyIRI's foF2 error is a little larger in G1 windows, 1.173 against 1.096
MHz, so the absolute gain is a little larger too, 0.22 against 0.21 MHz.
For foF2, G1 activity behaves like quiet time. On hmF2 the share is larger
in storms, 0.17 against 0.13, which holds by the same rule.

H2 holds, 3 of 3 seeds. During the 8 test storms with Dst at or below -100
nT, the network beats PyIRI on foF2 at 45 or 46 of 47 stations, median 1.17
against 1.50 MHz, and keeps the same share, about 0.34, that it has in quiet
time. It also passes E005's rule against rung 2 on storms, the first network
result on the storm split, and beats rung 3 at 43 or 44.

The geomagnetic indices carry the storm-time skill. Without Kp, Dst and AE
the network keeps 0.22 of PyIRI's foF2 error in quiet and G1 hours but only
0.08 to 0.14 in Dst storms, with intervals reaching below zero, so the gap
between the arms grows from about +0.07 to about +0.25. hmF2 shows the same
pattern. Cross-network comparisons, G1 against Dst, are described, not
tested.

Next: transfer to held-out stations, as planned, now E010. A storm-split driver
ablation, which index carries the storm gain, is the natural follow-up.

Not verified, after the run:

- Why NG's year test loss climbs. A guess is F10.7 extrapolation into 2014,
  whose flux is above every training year, but the curve was not split by
  test year.
- Whether G1's first 24 h dilute the G1 class. The window shape follows v1,
  and an hour-by-hour readout against Kp was not made.
- Whether the storm-split networks are worse in quiet time than the
  year-split ones. They were scored only on storm windows.
- The effect of the Python and torch versions. No E005 to E007 number was
  re-checked on this machine, though E002's and E004's checks match.

Addendum, 2026-11-18, after the record: the user's question was to compare
two definitions of a storm, Kp G1 or above against Dst at or below -100 nT,
on equal terms, with quiet time as the reference. This design does not do
that. G1 windows and quiet hours were read from the year split's networks,
which never saw 2014 or 2019, and Dst storms from the storm split's networks,
which trained on every year. So G1 against Dst mixes the storm definition with
a different network, training set and test years. The results above stand as
run, but they answer a narrower question: how driver skill changes with
activity within each split. A design that compares the definitions directly
is a new record.
