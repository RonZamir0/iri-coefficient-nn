# E014: transfer to high latitudes with high-latitude neighbours

Pre-registration, written 2026-11-30 before any network of this record
trained. The user approved the data task and this rerun on 2026-11-30 ("go
ahead with those next steps when fetching is done"). It freezes with the
smoke run. A change to anything below after that is a new experiment.

Serves: E1, the transfer radius, as the follow-up E012 called for. E012
found that held out, the 3 high-latitude stations fall below the
mid-latitude distance trend (Gakona -0.34, Tromso -0.38, Jang Bogo -0.51
of PyIRI's foF2 MSE removed), while the network trained on them does not.
In v1 none of them has a high-latitude training station within 1,800 km.
D16's `splits/v2.json` adds 10 stations, which puts Eielson 273 km from
Gakona and Kiruna 197 km from Tromso, in other folds.

Hypothesis: a nearby high-latitude training station closes much of the
transfer shortfall. For Gakona and Tromso, the held-out foF2 share rises
when the v2 stations are added. Refuted if neither rises.

Why it might fail: Gakona gains little even when seen (E012, share -0.02),
so there may be little to transfer to it. And the added stations have 1 to
8 years each, much of it near solar minimum, so they may teach the network
little about the solar-maximum test year 2014.

## Fixed before running

Everything is E010's protocol (D15) except the station set: D12's 61
inputs, E005's network, loss (D6), optimizer and early stopping, seeds 0, 1
and 2, the year split's train years for training, 2017 at the training
stations for early stopping, and 2014 and 2019 at the held-out stations
for scoring. Held-out stations enter no loss, scale or stopping decision.

Arms, all in one script and one run:

- V1: E010's held-out arm on v1's 49 stations and 5 folds, 15 networks. A
  reproduction check: its per-station test RMSE must match
  `data/e010/per_station.csv` (model LSO) to 1e-6 at every station and
  seed, or the run stops, since a difference would mean the pipeline
  changed rather than the stations.
- V2: the same on v2's 59 stations and 5 folds, 15 networks. Standardization
  and the D6 scale come from v2's own training hours and stations, as E010
  did for v1.
- S2: a network on all 59 stations, 3 networks, to tell a transfer
  shortfall from a station the network cannot correct even when seen.

Labels: `data/labels` for v1's stations and `data/labels_highlat` for the
added ones, read as they stand on 2026-11-30.

Quantities: per station and seed, share = 1 - (RMSE_net / RMSE_PyIRI)^2,
foF2, all test hours, scored with at least 100 hours (E010). For Gakona and
Tromso, delta = share_V2 - share_V1 within each seed.

Decision rule, applied once:

- A station improves if delta > 0 in at least 2 of 3 seeds and the median
  of the 3 deltas is 0.10 or more.
- The hypothesis holds if both Gakona and Tromso improve. It is refuted if
  neither has a median delta above 0. Anything else is partial.

Why 0.10: E012's shortfall below the trend was 0.18 to 0.35 at these two
stations, and E010's per-station shares vary by up to about 0.07 across
seeds, so 0.10 is beyond seed noise and short of closing the gap.

Reported, not deciding:

- Whether Gakona and Tromso, in V2, lie below, inside or above E012's
  mid-latitude 95% prediction interval at their v2 distance. The interval
  is refitted from `data/e012/per_station.csv` with E012's own function.
- Jang Bogo as a control. It gains no neighbour, so its delta should be
  small; a large change would mean adding stations changed the network
  broadly.
- The added stations with test-year hours (Eielson, Murmansk, Sodankyla,
  Thule and Yakutsk): V2 held-out share, S2 share, whether they beat
  PyIRI, and their place against E012's interval.
- No harm at mid latitudes: for the 42 mid-latitude stations of E012, V2
  against V1 per seed, how many improve, and the median delta.
- The same for hmF2 and for G1 storm hours (D14).
- S2 against E010's seen network at Gakona and Tromso, from
  `data/e010/per_station.csv` (model S). Not an exact comparison: S2 also
  trains on the added stations.
- Best validation loss and epoch of every network.

Sanity checks, printed before any result; a failure stops the run:

- E002's 2015 rung 0 and E004's year-split medians, on v1's 49 stations.
- v2's folds partition its 59 stations, and contain v1's folds.
- Each station's lat and lon in the label files matches v2's stored
  coordinates to 0.01 degrees.
- Distances to the nearest other-fold station: Gakona 273 km (Eielson),
  Tromso 197 km (Kiruna), Jang Bogo 3,626 km (HO54K), to 1 km.
- No held-out label reaches training, and each untrained network is rung 0.
- V1 against E010, as above.

Outputs: `scripts/e014_highlat_transfer.py` writes `data/e014/` with
per_station.csv, summary.json, run.log, curves and models (33 networks,
about 2.5 MB). Loss curves go to `brain/experiments/training/E014_*.png`.
The figure, from `scripts/e014_figure.py` after the run, shows each
high-latitude station's held-out share in v1 and v2 against distance, over
E012's mid-latitude line.

Run:

```bash
PYTHONPATH=src python3 scripts/e014_highlat_transfer.py --out data/e014
PYTHONPATH=src python3 scripts/e014_highlat_transfer.py --smoke --out <scratch>
```

Cost: 33 networks. E010 trained 18 in about 7 min, and loading 59 stations
takes longer than 49, so about 20 min.

Date and model: written 2026-11-30, Claude Opus 5.5. Network variant D,
MLP, lmax 8, D12's inputs.

Starting commit: fc6c0ee, with E012, E013, D16, `splits/v2.json`,
`scripts/place_from_sao.py`, `scripts/make_splits_v2.py` and this record
uncommitted. Run 2026-11-30, 23.4 min, Python 3.13.5 and torch 2.14.0.

Change: none from the protocol. The smoke run (one seed, 3 epochs, 2017
at held-out stations, 2.4 min) passed every check before the full run; its
readout is not a result.

Dev check lines, from `data/e014/run.log`:

```
check label-file coordinates against v2: max |difference| 0.0000 degrees -> match
check v2 year labels equal v1's -> match
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check 2015 rung 0 hmF2: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
check E004 year rung 0 foF2: median 1.094 against 1.094 -> match
check E004 year rung 2 foF2: median 1.060 against 1.060 -> match
check E004 year rung 0 hmF2: median 30.559 against 30.559 -> match
check E004 year rung 2 hmF2: median 30.090 against 30.090 -> match
check v2 folds partition 59 stations and contain v1's: sizes [12, 13, 11, 13, 10] -> match
check v2 nearest other-fold station to GA762: EI764 at 273 km against EI764 at 273 km -> match
check v2 nearest other-fold station to TR170: KI167 at 197 km against KI167 at 197 km -> match
check v2 nearest other-fold station to JB57N: HO54K at 3626 km against HO54K at 3626 km -> match
check inputs: 61 against 61 -> match
V1: 49 stations; standardization rows 55855; test hours 17520
check V1 against E010 held-out RMSE, every station and seed: max |difference| 2.13e-14 -> match
V2: 59 stations; standardization rows 63911; test hours 17520
VAL V2_seen: best validation loss by seed 1.4905, 1.4939, 1.4933; best epoch 7, 7, 10
foF2 all Gakona: held-out share v1 -0.322, -0.373, -0.343; v2 +0.147, +0.146, +0.116; delta median +0.469, up in 3 of 3 seeds -> improves; seen in v2 +0.135, +0.186, +0.194
foF2 all Tromso: held-out share v1 -0.478, -0.377, -0.381; v2 +0.201, +0.210, +0.212; delta median +0.593, up in 3 of 3 seeds -> improves; seen in v2 +0.306, +0.310, +0.321
foF2 all Jang Bogo: held-out share v1 -0.620, -0.405, -0.512; v2 -0.287, -0.505, -0.143; delta median +0.332, up in 2 of 3 seeds (control); seen in v2 +0.554, +0.560, +0.555
HYPOTHESIS foF2 all: Gakona improves, Tromso improves -> holds
foF2 all against E012's mid-latitude interval, v2 held-out medians: Gakona 273 km share +0.146 (seen +0.186) vs [+0.070, +0.613] inside; Tromso 197 km share +0.210 (seen +0.310) vs [+0.074, +0.618] inside; Jang Bogo 3626 km share -0.287 (seen +0.555) vs [-0.172, +0.412] below; Eielson 273 km share +0.321 (seen +0.428) vs [+0.070, +0.613] inside; Murmansk 138 km share +0.303 (seen +0.328) vs [+0.078, +0.622] inside; Sodankyla 266 km share +0.283 (seen +0.303) vs [+0.070, +0.613] inside; Thule 1310 km share +0.094 (seen +0.430) vs [+0.004, +0.542] inside; Yakutsk 2022 km share +0.524 (seen +0.613) vs [-0.046, +0.498] above
foF2 all mid-latitude stations: v2 held-out beats v1 at [24, 30, 16] of 42; median delta +0.002
foF2 G1 Gakona: held-out share v1 -0.057, -0.232, -0.095; v2 +0.187, +0.181, +0.138; delta median +0.244, up in 3 of 3 seeds -> improves; seen in v2 +0.253, +0.177, +0.227
foF2 G1 Tromso: held-out share v1 -0.326, -0.217, -0.268; v2 +0.264, +0.271, +0.274; delta median +0.542, up in 3 of 3 seeds -> improves; seen in v2 +0.380, +0.389, +0.405
foF2 G1 Jang Bogo: held-out share v1 -0.464, -0.350, -0.521; v2 -0.395, -0.459, -0.301; delta median +0.070, up in 2 of 3 seeds (control); seen in v2 +0.435, +0.400, +0.417
SECONDARY foF2 G1: Gakona improves, Tromso improves -> holds
hmF2 all Gakona: held-out share v1 -0.125, -0.124, -0.061; v2 +0.429, +0.390, +0.416; delta median +0.514, up in 3 of 3 seeds -> improves; seen in v2 +0.398, +0.330, +0.376
hmF2 all Tromso: held-out share v1 -0.315, -0.272, -0.271; v2 -0.041, -0.002, -0.025; delta median +0.270, up in 3 of 3 seeds -> improves; seen in v2 +0.119, +0.122, +0.112
hmF2 all Jang Bogo: held-out share v1 +0.239, +0.117, +0.171; v2 -0.355, -0.401, -0.327; delta median -0.519, up in 0 of 3 seeds (control); seen in v2 +0.635, +0.638, +0.641
SECONDARY hmF2 all: Gakona improves, Tromso improves -> holds
SECONDARY hmF2 G1: Gakona improves, Tromso improves -> holds
```

The operator check on 2026-11-30 at fc6c0ee: worst relative error 3.06e-15,
below 1e-10. All 14 tests pass.

Results, foF2, all test hours:

- V1 reproduces E010 at every station and seed, to 2.1e-14 in RMSE, so the
  V1 to V2 difference is the added stations and nothing else.
- The hypothesis holds, in every seed. Gakona's held-out share rises from
  -0.32 to -0.37 in v1 to +0.12 to +0.15 in v2, median delta +0.47.
  Tromso's rises from -0.38 to -0.48 to +0.20 to +0.21, median delta +0.59.
  Both now beat PyIRI and sit inside E012's mid-latitude interval at their
  new distance, 273 and 197 km. Held out, they are close to what the v2
  network gets when it sees them: Gakona 0.15 against 0.19, Tromso 0.21
  against 0.31.
- The added stations with a neighbour within 300 km transfer like
  mid-latitude stations: Eielson 0.32, Murmansk 0.30, Sodankyla 0.28, all
  inside the interval. Yakutsk, at 57 degrees QD and 2,022 km, is above it
  at 0.52. Thule, in the polar cap at 84 degrees QD and 1,310 km from
  Sondrestrom, is inside but low at 0.09, and below it on G1 hours (-0.61).
- No harm at mid latitudes: v2 beats v1 at 24, 30 and 16 of 42 stations,
  median delta +0.002, which is seed noise around zero.

Reported, not deciding:

- G1 storm hours: the same, both improve in every seed (Gakona +0.24,
  Tromso +0.54).
- hmF2: both improve in every seed (Gakona +0.51, to 0.42, above the
  interval; Tromso +0.27, to about 0). hmF2 still transfers worse than foF2
  at Tromso.
- The control moved. Jang Bogo gains no neighbour, yet its foF2 share
  changed by a median +0.33 (up in 2 of 3 seeds, -0.62 to -0.41 becoming
  -0.51 to -0.14) and its hmF2 share by -0.52 (down in every seed). It
  stays below the interval on foF2. So adding high-latitude stations
  changed what the network does at high latitudes generally, not only near
  the new stations. Part of Gakona's and Tromso's foF2 gain may be that
  general change rather than proximity; this record cannot separate the
  two. The targets' gains are larger, in every seed and in both
  parameters, where the control's go both ways.

Decision: the high-latitude shortfall E012 found is mostly a coverage
problem. With a high-latitude training station within about 300 km, an
auroral-zone station the network never saw gains about as much as a
mid-latitude station at the same distance. The polar cap is not covered:
Thule and Jang Bogo, with no training station within 1,300 km, stay poor.
For the final model this supports including the v2 stations (step 2 of
the plan in `state.md`) and limits a PyIRI fallback to the polar cap and
to high-latitude sites far from any training station, rather than to all
of QD 60 degrees and above. No decision is added; that belongs to the
final model's decision.

Not verified, at the run:

- How far "nearby" reaches at high latitudes. The targets are at 197 and
  273 km; nothing tests 500 to 1,500 km in the auroral zone except Thule
  and Yakutsk, which sit in different regimes.
- Whether proximity or the general high-latitude change drives the
  targets' foF2 gain; the control says both act.
- The added stations' label quality was not inspected beyond the loader's
  bounds.

Not verified, at writing:

- Whether the added stations' labels are as clean as v1's. The fetchers'
  bounds and E001's loader apply, but no one has looked at these stations'
  residuals. Murmansk's foF2 is sparse, about 17 valid hours a day.
- Whether `data/labels` itself has days dropped by NOAA's rate limit. An
  audit is running; E014 reads the labels as they stand, so V1 can match
  E010, and any fix is a separate decision.
- Fold assignment by farthest nearest member spreads stations, but with
  only 2 target stations the result rests on 2 stations and 3 seeds.
