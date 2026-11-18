# E010: transfer to held-out stations, crossed with the year split

Pre-registration, drafted 2026-11-17 before any E010 code exists or any E010
network is trained. Not yet frozen: it is frozen on the user's confirmation,
and a change after that is a new experiment.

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
  in 2017. It is E007's W1 setup on this record's hours. It measures what
  holding a station out costs, and decides nothing.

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
- Arm S's foF2 test medians are compared with E007's W1, 0.847, 0.853 and
  0.854 MHz. The hours differ slightly, so a mismatch is reported, not
  stopping.

Outputs: `scripts/e010_station_transfer.py` writes
`data/e010/per_station.csv` (seed, arm, fold, station, parameter, years,
model, n, RMSE, bias, nearest_train_km), `data/e010/summary.json`, and each
network's training curve and model. The figure is
`brain/experiments/E010_station_transfer.png`, from `scripts/e010_figure.py`:
per-station g against d for foF2 and hmF2, with rung 0 at zero, arm S's
share drawn alongside, and the binned medians.

Cost: 15 fold networks and 3 seen networks. E005 took about 1.1 min per
network with 175 inputs on 49 stations, so about 20 min.

Date and model: drafted 2026-11-17, Claude Opus 5.5. Network variant D, MLP,
lmax 8, D12's 1-day window.

Starting commit: set when the record is frozen. Drafted at da82c31.

Not verified, at drafting:

- Early stopping sees only training stations, so it cannot detect a
  correction that helps them and hurts held-out ones. That is the honest
  setup for a held-out station, but it may stop later than is best there.
- Distance to the nearest training station is one summary of geometry. A
  station between two training stations and one beyond the edge of the
  network can have the same d.
- 5 networks share each seed, so seed-to-seed spread mixes initialization
  with which fold a station fell in.
- Storms are not read out. Drafted when the test years held 1 Dst storm;
  under D14 they hold 21 G1 events, so a storm readout is possible and is
  a choice to make before freezing.
