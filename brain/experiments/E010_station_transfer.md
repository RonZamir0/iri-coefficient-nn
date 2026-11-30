# E010: transfer to held-out stations, crossed with the year split

Pre-registration, drafted 2026-11-17 before any E010 code exists or any E010
network is trained, and revised 2026-11-22 with the user's choices: early
stopping on training stations only, the seen arm kept, and a G1 storm
readout added under D14. Frozen 2026-11-22 on the user's confirmation. A
change to anything below is a new experiment. It is decision D15.

Serves: E1, variant D, the transfer radius under leave-station-out (D8), on
the station folds of `splits/v1.json` crossed with the year split. It is the
first record to test a network at stations it never trained on.

Hypothesis: variant D's correction transfers to stations held out of
training. On foF2 in the test years, the network trained without a station's
fold beats PyIRI as shipped (rung 0, the bar under D7) at that station at
significantly more than half of the scored stations. Refuted if it does so at
half of them or fewer.

Why it might fail: every E005 to E007 test station also trained in other
years, so their gain may rest on the basis fitting each station's own error
pattern. At lmax 8 the correction resolves about 2,200 km, so a held-out
station inherits whatever its neighbours taught. 9 of the 49 stations are
more than 2,000 km from any station in the other folds, up to 5,596 km, and
there the inherited correction may be wrong.

## Fixed before running

Everything is as frozen in E005 except the inputs, which follow D12, and the
station sets. The script imports E005's functions rather than copying them:
the same labels, bounds, PyIRI (D1), basis at lmax 8 with each hour's own
month, model, loss (D6), optimizer, batch size, epochs, patience, early
stopping with epoch 0 a candidate, seeds 0, 1 and 2, and scoring.

Inputs, D12: arm W1 of E007, 61 inputs. Daily F10.7 for d* and d* - 1, the
trailing 81-day mean, Kp for the last completed block and the 7 before it,
Dst and log(1 + AE) for rows H - 1 to H - 24, and day-of-year as sine and
cosine. Timing as D11's addendum. They are the first columns of E005's input
blocks, as E007 takes them.

Hours: those with all 61 inputs and a PyIRI prediction, in every set and
every arm alike, with the count reported. Standardization is E005's rule
applied to the 61 columns: one mean and SD per index over the year split's
train hours that have all 61 inputs, shared by all lags of that index and by
every fold and arm. Inputs carry no station information, so this does not
leak a held-out station.

Station sets: the 5 folds of `splits/v1.json` (9 to 11 stations, co-located
instruments together, D10 addendum). The headline train and validation lists
of D10 are not used here. Fold f's network:

- Trains on the stations of the other 4 folds, train hours of the year split
  (8 years, 72 h gaps, storm windows by their storm's year).
- Early-stops on the same stations in 2017. Held-out stations enter no loss,
  scale or stopping decision.
- Is scored on fold f's stations in the test hours, 2014 and 2019.
- Its D6 scale is PyIRI's residual SD over its own training cells.

Each station is held out exactly once, so each seed gives one held-out RMSE
for every station, from 5 networks.

Arms:

- LSO: the 5 fold networks, per seed. This is the tested arm.
- S, seen: one network trained on all 49 stations, with validation on all 49
  in 2017. It is exactly E008's year-split arm D: the same inputs, hours,
  standardization, scale and code. It measures what holding a station out
  costs, and decides nothing.

Baselines, on the same station-hours as the network:

- Rung 0, PyIRI as shipped. The bar (D7).
- Rung 1, the global offset over fold f's training cells, as a reference.
- Rungs 2 and 3 cannot be fitted at a held-out station and are not scored
  for LSO.

Metric: RMSE per station and parameter on the test hours. A station is
scored with at least 100 test hours. Summaries are medians and means across
scored stations, never a pooled RMSE. share_X is 1 - (RMSE_X / RMSE_rung0)^2
per station, and its median across stations.

Decision rule, foF2, all test hours, applied once to each seed:

- A seed passes if LSO's median RMSE is below rung 0's and LSO beats rung 0
  at k or more of n scored stations, k from E005's one-sided sign test (31
  at n = 49).
- Holds: at least 2 of 3 seeds pass.
- Refuted: at least 2 of 3 seeds beat rung 0 at n / 2 stations or fewer.
- Otherwise inconclusive.

Transfer radius, reported, not deciding. d is each station's great-circle
distance to the nearest station in the other folds, as E004 computes it. g
is the station's share of rung 0's foF2 MSE removed by LSO, the median of
its 3 seeds.

- Spearman correlation of g with d, and its two-sided p value.
- Median g and the count of stations with g > 0 in 4 distance bins: under
  500 km (9 stations), 500 to 1,000 (16), 1,000 to 2,000 (15) and 2,000 km
  or more (9). Counts are from E004's distances; the run re-checks them.
- The crossing distance: fit g = a + b d by least squares over scored
  stations. If b < 0 and -a / b lies within the observed d, that is the
  distance where the network crosses PyIRI. Otherwise report that no
  crossing is seen out to the largest observed d, with the sign of the fit
  there.

Transfer gap, reported, not deciding:

- R_T = share_LSO / share_S, within a seed, then the median of the 3 seeds.
  It is the part of the seen network's gain that survives holding the
  station out.
- The count of stations where S beats LSO, and g_S - g against d, with the
  same Spearman correlation and bins.

Also reported, not deciding:

- hmF2 by the same rule and quantities.
- Each test year alone. 2014 is above every training year in F10.7.
- Each fold's count of stations beating rung 0, against the k a sign test
  would need at that fold's n (8 of 9, 9 of 10, 9 of 11). Folds are too
  small to decide on.
- LSO against rung 1, counts and medians.
- G1 storm readout (D14): the same quantities on the test hours inside G1
  windows only, the 21 events of 2014 and 2019 (1,999 hours). A station is
  scored there with at least 100 hours, as E008's year-split G1 class. It
  gives LSO's share and counts against rung 0, the transfer radius on storm
  hours (Spearman, bins and crossing as above) and R_T. G1 windows come from
  the 175 events of `splits/g1_v1.json`. Nothing here decides.
- The best validation loss of each fold, arm and seed, and the best epoch.

Sanity checks, printed before any result. A failed check stops the run
unless marked reported.

- E005's checks, by the shared code: `python -m iricoeff.basis` run before,
  E002's 2015 rung 0, E004's year medians for rungs 0 and 2, F_SH mode 0,
  and the untrained network matching rung 0 on the test hours to 1e-6.
- The input count is 61, by group 2, 1, 8, 24, 24 and 2, and the columns are
  the newest lags of E005's blocks.
- The folds partition the 49 stations, each held out once.
- For each fold, the labels its network trains and early-stops on have no
  finite value at a held-out station.
- Distances to the nearest training station match E004's
  `nearest_train_km` to 1 km.
- Arm S reproduces E008's year-split arm D: best validation losses 1.5211,
  1.5200 and 1.5267, at best epochs 7, 13 and 8. It runs on the same machine
  and code, so a mismatch stops the run.

Training curves, by the standing rule: each network logs loss on its
training stations in the train years, on its training stations in 2017
(validation), and on its held-out stations in 2014 and 2019 (test), after
every epoch. The test line is for inspection only; it shows whether the
held-out stations would have preferred an earlier epoch. One figure per fold
and one for the seen arm, in `brain/experiments/training/`, in plain words.

Outputs: `scripts/e010_station_transfer.py` writes
`data/e010/per_station.csv` (seed, arm, fold, station, parameter, years,
model, n, RMSE, bias, nearest_train_km), `data/e010/summary.json`, and each
network's training curve and model. The figure is
`brain/experiments/E010_station_transfer.png`, from `scripts/e010_figure.py`:
per-station g against d for foF2 and hmF2, with rung 0 at zero, arm S's
share drawn alongside, and the binned medians.

Cost: 15 fold networks and 3 seen networks. E008 trained 12 networks in 8
min, so about 15 min.

Date and model: drafted 2026-11-17, Claude Opus 5.5. Network variant D, MLP,
lmax 8, D12's 1-day window.

Starting commit: 0db1e42, with this record, D15 and the script uncommitted.
Drafted at da82c31.

Not verified, at drafting:

- Early stopping sees only training stations, so it cannot detect a
  correction that helps them and hurts held-out ones. That is the honest
  setup for a held-out station, but it may stop later than is best there.
- Distance to the nearest training station is one summary of geometry. A
  station between two training stations and one beyond the edge of the
  network can have the same d.
- 5 networks share each seed, so seed-to-seed spread mixes initialization
  with which fold a station fell in.
- The G1 storm readout rests on 21 events in two years, and each held-out
  station sees only those of its own test hours, so it is thinner than the
  all-hours result.

## Run

Run: 2026-11-22 20:35 PST, Claude Opus 5.5, Apple M3 CPU, Python 3.13.5,
torch 2.14.0. `PYTHONPATH=src python3 scripts/e010_station_transfer.py
--out data/e010`, log in `data/e010/run.log`. Total 7.3 min, half the
estimate.

Starting commit: 0db1e42. The working tree held this record, D15, the
script and E005's `monitor` change, which lets a monitored set carry its
own labels so test loss is read at held-out stations only.

Change: none from the frozen design. A smoke run (one seed, 3 epochs,
readout on 2017) passed every check in 1.1 min. After it, and before the
real run, one log line was added that reports each set's hour count and how
many hours were dropped for missing inputs or PyIRI, as the record asks.
It changes no computation.

Dev check lines:

```
  foF2     max relative error 2.49e-15     (python -m iricoeff.basis, 2026-11-22)
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check E004 year rung 0 foF2: median 1.094 against 1.094 -> match
check E004 year rung 2 foF2: median 1.060 against 1.060 -> match
check F_SH mode 0: max |value - 1| 0.00e+00
check folds partition the 49 stations: sizes [10, 11, 9, 10, 9] -> match
check distances against E004: max |difference| 0.000 km; bins (9, 16, 15, 9) against (9, 16, 15, 9) -> match
G1 windows in the test years: 1999 hours, 21 peaks
check inputs: 61 against 61 -> match; groups f107 2, f107_81 1, kp 8, dst 24, log1p_ae 24, doy 2
year train: 69720 hours, 207 dropped for missing inputs or PyIRI
year val: 8760 hours, 0 dropped for missing inputs or PyIRI
year test: 17520 hours, 0 dropped for missing inputs or PyIRI
check seen network against E008 year arm D: val (1.5211, 1.52, 1.5267), epochs (7, 13, 8) against (1.5211, 1.52, 1.5267), (7, 13, 8) -> match
fold1: train 55704 hours, val 8760; D6 scale foF2 1.168, hmF2 33.810; check finite train or val labels at held-out stations 0 -> match
fold5: train 55674 hours, val 8760; D6 scale foF2 1.158, hmF2 32.472; check finite train or val labels at held-out stations 0 -> match
RULE foF2 all seed 0: held-out median 0.898 vs PyIRI 1.094, beats PyIRI at 43 of 49 (need 31) -> pass; beats rung 1 at 42; share +0.284, seen share +0.332; per group group 1 10/10 (k 9), group 2 9/11 (k 9), group 3 8/9 (k 8), group 4 9/10 (k 9), group 5 7/9 (k 8)
RULE foF2 all seed 1: held-out median 0.900 vs PyIRI 1.094, beats PyIRI at 43 of 49 (need 31) -> pass; beats rung 1 at 41; share +0.302, seen share +0.352; per group group 1 10/10 (k 9), group 2 9/11 (k 9), group 3 8/9 (k 8), group 4 9/10 (k 9), group 5 7/9 (k 8)
RULE foF2 all seed 2: held-out median 0.895 vs PyIRI 1.094, beats PyIRI at 44 of 49 (need 31) -> pass; beats rung 1 at 42; share +0.293, seen share +0.348; per group group 1 10/10 (k 9), group 2 9/11 (k 9), group 3 9/9 (k 8), group 4 9/10 (k 9), group 5 7/9 (k 8)
HYPOTHESIS foF2 all: 3 of 3 seeds pass -> holds
RADIUS foF2 all held-out share: Spearman -0.556 (p 0.000); 0-500 km: n 9, median +0.441, 9 above 0; 500-1000 km: n 16, median +0.317, 15 above 0; 1000-2000 km: n 15, median +0.293, 14 above 0; 2000- km: n 9, median +0.167, 5 above 0; fit slope -0.126 per 1000 km, crosses 0 at 3139 km
GAP foF2 all seen minus held-out share: Spearman +0.485 (p 0.000); 0-500 km: n 9, median +0.027, 7 above 0; 500-1000 km: n 16, median +0.052, 13 above 0; 1000-2000 km: n 15, median +0.052, 15 above 0; 2000- km: n 9, median +0.096, 9 above 0; fit slope +0.081 per 1000 km, no crossing out to 5596 km, fit there +0.455; R_T by seed 0.855, 0.858, 0.841, median 0.855; seen beats held-out at [42, 46, 44] of 49
SECONDARY foF2 G1: 3 of 3 seeds pass -> holds
RADIUS foF2 G1 held-out share: Spearman -0.601 (p 0.000); 0-500 km: n 9, median +0.375, 9 above 0; 500-1000 km: n 15, median +0.329, 15 above 0; 1000-2000 km: n 15, median +0.288, 13 above 0; 2000- km: n 9, median +0.069, 6 above 0; fit slope -0.114 per 1000 km, crosses 0 at 3304 km
GAP foF2 G1 seen minus held-out share: Spearman +0.468 (p 0.001); 0-500 km: n 9, median +0.028, 9 above 0; 500-1000 km: n 15, median +0.040, 15 above 0; 1000-2000 km: n 15, median +0.045, 14 above 0; 2000- km: n 9, median +0.084, 9 above 0; fit slope +0.068 per 1000 km, no crossing out to 5596 km, fit there +0.394; R_T by seed 0.719, 0.855, 0.836, median 0.836; seen beats held-out at [45, 41, 43] of 48
RULE hmF2 all seed 0: held-out median 30.127 vs PyIRI 30.559, beats PyIRI at 27 of 47 (need 30) -> no pass; beats rung 1 at 35; share +0.054, seen share +0.123; per group group 1 6/10 (k 9), group 2 5/9 (k 8), group 3 7/9 (k 8), group 4 4/10 (k 9), group 5 5/9 (k 8)
RULE hmF2 all seed 1: held-out median 29.695 vs PyIRI 30.559, beats PyIRI at 29 of 47 (need 30) -> no pass; beats rung 1 at 34; share +0.050, seen share +0.133; per group group 1 6/10 (k 9), group 2 5/9 (k 8), group 3 8/9 (k 8), group 4 4/10 (k 9), group 5 6/9 (k 8)
RULE hmF2 all seed 2: held-out median 30.085 vs PyIRI 30.559, beats PyIRI at 28 of 47 (need 30) -> no pass; beats rung 1 at 35; share +0.051, seen share +0.128; per group group 1 6/10 (k 9), group 2 5/9 (k 8), group 3 8/9 (k 8), group 4 4/10 (k 9), group 5 5/9 (k 8)
SECONDARY hmF2 all: 0 of 3 seeds pass -> inconclusive
RADIUS hmF2 all held-out share: Spearman -0.300 (p 0.040); 0-500 km: n 9, median +0.078, 5 above 0; 500-1000 km: n 16, median +0.080, 11 above 0; 1000-2000 km: n 14, median +0.053, 8 above 0; 2000- km: n 8, median -0.014, 4 above 0; fit slope -0.055 per 1000 km, crosses 0 at 2009 km
GAP hmF2 all seen minus held-out share: Spearman +0.319 (p 0.029); 0-500 km: n 9, median +0.072, 7 above 0; 500-1000 km: n 16, median +0.052, 16 above 0; 1000-2000 km: n 14, median +0.095, 13 above 0; 2000- km: n 8, median +0.183, 8 above 0; fit slope +0.077 per 1000 km, no crossing out to 5596 km, fit there +0.455; R_T by seed 0.441, 0.373, 0.395, median 0.395; seen beats held-out at [43, 42, 44] of 47
SECONDARY hmF2 G1: 3 of 3 seeds pass -> holds
```

The full lines for every block, year and fold are in `data/e010/run.log`.

foF2 by test year, held-out network, seeds 0, 1, 2. 2014: beats PyIRI at
40, 37 and 39 of 45, share 0.30, 0.28 and 0.32. 2019: 36, 37 and 37 of 46,
share 0.28, 0.27 and 0.27. Seed 1's medians: 2014, 1.017 against PyIRI's
1.298 MHz; 2019, 0.745 against 0.863. The gain holds in 2014, whose solar
flux is above every training year.

foF2 on G1 storm hours, seeds 0, 1, 2: held-out median 0.977, 0.957 and
0.955 against PyIRI's 1.173 MHz, beating it at 43 of 48 in every seed,
share 0.25 to 0.30; the seen network's share is 0.35.

hmF2 on G1 storm hours: held-out median 29.64 to 29.88 against PyIRI's
32.25 km, beating it at 33 or 34 of 44, share 0.08 to 0.10; seen 0.17.
hmF2 by year: in 2014 the held-out network beats PyIRI at only 17 or 18 of
33 stations, share 0.03 to 0.07; in 2019 at 28 to 30 of 44.

Best validation loss and epoch by seed: seen 1.5211, 1.5200, 1.5267 at 7,
13, 8; fold 1 1.5602, 1.5643, 1.5688 at 18, 12, 7; fold 2 1.5604, 1.5667,
1.5693 at 29, 20, 22; fold 3 1.6167, 1.6103, 1.6070 at 9, 14, 6; fold 4
1.5751, 1.5800, 1.5779 at 5, 7, 5; fold 5 1.2532, 1.2464, 1.2479 at 19, 9,
6. Folds differ in validation loss because their validation stations
differ.

Figure: `E010_station_transfer.png`, by `scripts/e010_figure.py`. One dot
per station, the share of PyIRI's MSE removed (median of 3 seeds) against
distance to the nearest training station, for the held-out network and the
seen one, joined by a line, with medians by distance band. Its counts use
each station's median over seeds, so they can differ by one from the
per-seed counts above.

Map, added at the user's request after the run: `E010_station_map.png`, by
the same script (it needs cartopy, added to the requirements for figures
only). Each station is coloured by the foF2 share removed by the network
that never saw it, and every station has a 2,000 km geodesic circle, the
reach out to which the held-out gain stayed reliable. The 2,000 km is read
from the distance bins, not fitted. The projection is Equal Earth, so the
polar cap around Jang Bogo, whose circle encloses the South Pole, shows at
its true area. Circles around stations below 20 or above 60 degrees
quasi-dipole latitude are hatched as reach not established, since the
reach was measured mostly at mid-latitude stations. Those bands are
conventional values chosen after seeing these results, so the hatching is
exploratory. All 3 high-latitude stations lose (Gakona, Tromso, Jang Bogo);
of the 5 low-latitude ones only Hainan loses, and CAJ2M, Fortaleza, Sao
Luis and Jicamarca gain 0.17 to 0.44. Hobart and Port Stanley lose
narrowly at mid latitudes.

Training curves, `training/E010_seen.png` and `training/E010_fold1.png` to
`E010_fold5.png`. In every network validation flattens within a few epochs
while train loss keeps falling. On held-out stations (the test line) the
loss is lowest within the first 5 epochs in folds 1, 3 and 4 and drifts up
slowly after, so stopping on training stations stops somewhat late for
them, as the record expected. Fold 2's test line is flat. Fold 5's test
line is above its untrained value at every epoch and rises throughout, yet
7 of its 9 stations gain on foF2. Its pooled loss is dominated by stations
with many hours and large hmF2 losses: JI91J Jicamarca (hmF2 share -0.50,
13,469 hours), TR170 Tromso (-0.27, 12,964) and PSJ5J Port Stanley (-0.09).

Decision: the hypothesis holds, 3 of 3 seeds. A network that never saw a
station beats PyIRI on foF2 there at 43 or 44 of 49 stations, median 0.895
to 0.900 against 1.094 MHz, removing 0.28 to 0.30 of PyIRI's MSE at the
median station. It keeps 0.86 of the seen network's gain (R_T). The gain
falls with distance (Spearman -0.56): median share 0.44 under 500 km, 0.29
to 0.32 out to 2,000 km, 0.17 beyond, where only 5 of 9 stations gain. The
linear fit crosses zero at about 3,100 km, but beyond 2,000 km the sign is
mixed rather than declining smoothly. G1 storm hours tell the same story,
with a weaker far tail (median 0.07 beyond 2,000 km).

hmF2 does not transfer well: the rule is inconclusive, 27 to 29 of 47
against 30 needed, share 0.05, and R_T 0.40. The seen network removes 0.12
to 0.13, so most of its hmF2 gain is station-specific. On G1 storm hours
hmF2 does pass, 33 or 34 of 44.

Next: write up, then the follow-ups in `state.md`. A model for use would
be trained on all stations, with these held-out numbers as its expected
error at a new site; that is its own decision.

Exploratory, observed after the results and not tested. The stations where
the held-out network loses on foF2 are mostly geophysically unusual and far
from training stations: JB57N Jang Bogo, Antarctica (-0.51, 3,626 km),
TR170 Tromso, auroral (-0.38, 1,804 km), GA762 Gakona, auroral (-0.34,
3,509 km; it also loses when seen, as in E005), HA419 Hainan, near the
equatorial anomaly crest (-0.20, 2,117 km), and HO54K Hobart (-0.06). All
but GA762 gain when seen. Distance may partly stand for magnetic latitude
regime. A test would bin or regress the share on quasi-dipole latitude as
well as distance, as its own record.

Not verified, after the run:

- The transfer radius is one fit over 49 stations, 9 of them beyond 2,000
  km, so the crossing distance is weakly constrained. No interval was
  computed for it.
- Distance and latitude regime are confounded in this station set: the far
  stations are polar, auroral or equatorial. The run cannot separate them.
- Each fold's network is early-stopped on its training stations. Folds 1,
  3 and 4's held-out loss was lower a few epochs earlier, so the held-out
  numbers are slightly pessimistic for them. This is the frozen setup and
  was not changed.
- The seen network is scored on stations it trained on in other years, so
  R_T compares against a gain that includes station-specific learning.
- MZ152 is scored with 160 test hours, just above the 100-hour floor.
