# E015: the baseline ladder on the final dataset

Serves: step 2 of the final-model plan in state.md, the re-baseline. It
reruns E004's rungs 0 to 3 on the final dataset of D17 and pins the check
numbers that the final model's scripts reproduce before they train. It also
writes the shared loader for that dataset, `scripts/final_data.py`.

The test years 2023 and 2024 are locked (D17): scored once per final model
version, never used for a choice. So this record scores on the validation
years and never reads a test-year label. They were 2001 and 2017 as written;
D18 made them 2014 and 2017 (Deviations). The script blanks
every test-year label as soon as the data is loaded and asserts that none
is left.

Hypothesis: per-station offsets carry over between years on the final
dataset too. On the validation years, rung 2 beats rung 0 on foF2 RMSE at
more than half of the scored stations. Refuted if it does so at half or
fewer. E004 found 47 of 49 on its year test; a station mix with more
high-latitude and short-record sites, and a solar-maximum year, could
change that.

Fixed before running:

- Data: `splits/v3.json`'s 103 admitted stations, 2000 to 2024, labels from
  `data/labels_full/`, drivers from `data/drivers_full.parquet` (1999 to
  2024; 1999 only pads the driver history). The data unit, bounds and PyIRI
  as shipped are E004's, through the same functions (`e001_gate.load_labels`,
  `e001_gate.pyiri_shipped`, `e005_first_network.load_all_with_basis` with
  its year range made an argument). Days without F10.7 have no prediction
  and drop from every rung alike.
- Loader check, before anything else: the same loader, pointed at
  `data/labels` for 2015 at E002's 46 stations, must reproduce E002's rung 0
  pooled RMSE and count (foF2 n 271,942, 1.344 MHz; hmF2 n 192,290, 32.299
  km). If it does not, stop.
- Data-version readout, not a rule: rung 0 in 2015 at the same 46 stations
  from `data/labels_full/`, to show what the refetch changed (more hours,
  expected to be about 20% more, and the RMSE).
- Rungs 0 to 3 as E004 (means, fallbacks at 100 station hours and 20 bin
  hours), fitted on the v3 train hours, scored per station on the
  validation hours. A station is scored with at least 100 validation hours.
  Readouts for all validation hours, 2001 alone, 2017 alone, and the hours
  inside the G1 event windows of the validation years (49 events), the
  last with a 95% interval on the median from 1,000 resamples of the
  events.
- Station axis: the 5 v3 folds. Rung 1 is fitted on the other folds' train
  hours and scored on the held-out fold's validation hours. Rungs 0 and 1
  only, as E004 (D7). The distance to the nearest training station is kept
  per station.
- Metric and summaries as E004: per-station RMSE in MHz and km, the median
  and mean across scored stations, the median share of rung 0's MSE
  removed, counts of stations where each rung beats rung 0.
- Bars for the final model, as D7: rung 2 on the time axes, rung 0 on the
  station axis, with rung 3 as a stronger reference. The final model's
  scripts must reproduce this record's validation medians for rungs 0 and 2
  to the printed precision before training.
- Flag, not a stop rule: rung 3 removes more than 80% of rung 0's foF2 MSE
  at the median station on the validation years.

Date and model: 2026-12-01. Claude Opus 5.5. No network trained.

Starting commit: 5becb8c.

## Deviations

- The first run, on `splits/v3.json` as written above, scored no station in
  2001: NOAA's daily files barely exist before 2010 (31 of 532 listed
  station-years in 2000 to 2009, one in 2001). Its log is kept as
  `data/e015/run_v3.log`. The user then decided D18: data 2010 to 2024,
  validation 2014 and 2017, `splits/v4.json`, with the same 103 stations
  and folds. The record was rerun on v4 with nothing else changed: same
  rungs, readouts (2014 in place of 2001, and v4's 32 validation G1
  events), hypothesis, flag and loader check. The hypothesis and rules
  were not changed after the first run, whose hypothesis also held (37 of
  69, 2017 only). The change was forced by missing data, not by the
  outcome. Rung 0 in 2017 is the same in both runs (0.913 MHz); the fitted
  rungs move a little because the training years changed (rung 2, 0.905
  to 0.898).

## Run

```bash
PYTHONPATH=src python3 scripts/e015_final_baselines.py --out data/e015
```

Outputs: `data/e015/` with per_station.csv, summary.json and run.log from
the screened rerun (below); the unscreened v4 run is in
`data/e015/noscreen/` and the v3 run's files carry a `_v3` suffix. The loader's cache is
`data/final/1998190f4507b701/` (about 330 MB, built in 2.4 min).

Starting commit: 5becb8c, with D18, `splits/v4.json`, `final_data.py`,
this script and the loader's year argument uncommitted. Run 2026-12-01,
about 4 min, Python 3.13.5.

Dev check lines, unscreened run, from `data/e015/noscreen/run.log`:

```
check loader, data/labels 2015 rung 0 foF2 at 46 stations: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check loader, data/labels 2015 rung 0 hmF2 at 46 stations: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
building the final-data cache data/final/1998190f4507b701 (103 stations, 2010 to 2024)
built in 2.4 min
stations 103, hours 131496, days without PyIRI 4; test-year labels blanked: 17544 hours
data version, data/labels_full 2015 rung 0 foF2 at the same 46 stations: n 277840 (+2.2% against E002), rmse 1.340
data version, data/labels_full 2015 rung 0 hmF2 at the same 46 stations: n 198177 (+3.1% against E002), rmse 32.185
HYPOTHESIS: validation foF2, rung 2 beats rung 0 at 63 of 84 -> holds
FLAG: rung 3 removes 0.093 of rung-0 foF2 MSE at the median station on the validation years vs 0.8 -> not raised
PINS for the final model's check, validation medians: {'foF2': {0: 1.145, 2: 1.104}, 'hmF2': {0: 32.518, 2: 31.729}}
```

`scripts/make_splits_v3.py` with its defaults still reproduces
`splits/v3.json` byte for byte apart from the date.

Results, unscreened, medians across scored stations (all lines in
`data/e015/noscreen/run.log`):

| Readout | Stations | Rung 0 | Rung 1 | Rung 2 | Rung 3 | Rung 2 beats rung 0 |
|---|---|---|---|---|---|---|
| foF2, validation | 84 | 1.145 MHz | 1.141 | 1.104 | 1.103 | 63 |
| foF2, 2014 | 77 | 1.300 | 1.254 | 1.199 | 1.178 | 59 |
| foF2, 2017 | 69 | 0.913 | 0.925 | 0.898 | 0.853 | 38 |
| foF2, G1 events | 83 | 1.188 | 1.178 | 1.164 | 1.159 | 60 |
| hmF2, validation | 69 | 32.518 km | 32.659 | 31.729 | 30.309 | 49 |
| hmF2, G1 events | 67 | 34.592 | 33.971 | 33.113 | 32.082 | 44 |
| foF2, held-out fold | 84 | 1.145 | 1.142 | | | |

- The hypothesis holds: rung 2 beats rung 0 at 63 of 84 stations on
  validation foF2. It is weaker than E004's 47 of 49, and weakest in 2017
  (38 of 69): at solar minimum the station offsets barely carry over.
- PyIRI's error is larger at solar maximum: 1.30 MHz median in 2014
  against 0.91 in 2017. Station offsets also help more there (share 0.043
  against 0.008).
- The flag is not raised. Rung 3 removes 0.093 of rung 0's foF2 MSE at the
  median station, so offsets leave most of PyIRI's error for the drivers.
- The bars for the final model are rung 2 at 1.104 MHz and 31.73 km on the
  time axes and rung 0 at 1.145 MHz on the held-out folds; the pins are
  rung 0 and rung 2's validation medians.

## Screened rerun (D19)

After these results the user decided D19: drop station-years with more
than 20% of daytime foF2 below 2 MHz, a label-only rule applied in
`final_data.py`. E015 was rerun unchanged on the screened data, 2026-12-01
at a61e4f8 with D19 uncommitted, about 4 min. The screen dropped exactly
the four station-years it was written against, none in the test years:

```
D19 screen: dropped AS237 2014, daytime foF2 below 2 MHz in 61% of hours
D19 screen: dropped KB548 2014, daytime foF2 below 2 MHz in 28% of hours
D19 screen: dropped TK356 2014, daytime foF2 below 2 MHz in 21% of hours
D19 screen: dropped AS237 2015, daytime foF2 below 2 MHz in 30% of hours
HYPOTHESIS: validation foF2, rung 2 beats rung 0 at 64 of 84 -> holds
FLAG: rung 3 removes 0.096 of rung-0 foF2 MSE at the median station on the validation years vs 0.8 -> not raised
PINS for the final model's check, validation medians: {'foF2': {0: 1.125, 2: 1.077}, 'hmF2': {0: 32.518, 2: 31.729}}
```

The loader check matched again. AS237 keeps 6,445 training foF2 hours.

| Readout, screened | Stations | Rung 0 | Rung 1 | Rung 2 | Rung 3 | Rung 2 beats rung 0 |
|---|---|---|---|---|---|---|
| foF2, validation | 84 | 1.125 MHz | 1.116 | 1.077 | 1.055 | 64 |
| foF2, 2014 | 74 | 1.285 | 1.249 | 1.188 | 1.171 | 58 |
| foF2, 2017 | 69 | 0.913 | 0.925 | 0.891 | 0.849 | 38 |
| foF2, G1 events | 83 | 1.175 | 1.168 | 1.138 | 1.096 | 62 |
| hmF2, validation | 69 | 32.518 km | 32.659 | 31.729 | 30.309 | 49 |
| hmF2, G1 events | 67 | 34.592 | 33.971 | 33.113 | 32.082 | 44 |
| foF2, held-out fold | 84 | 1.125 | 1.119 | | | |

hmF2 is unchanged: none of the screened station-years has validation hmF2.
The 2014 foF2 readout loses 3 stations, whose only 2014 labels were the
screened ones.

Decision: the screened numbers are the final model's bars and pins, on
`splits/v4.json` with D19: rung 2 at 1.077 MHz and 31.73 km on the time
axes, rung 0 at 1.125 MHz on the held-out folds. The final model's script
must reproduce rung 0 and rung 2's validation medians, 1.125 and 1.077 MHz,
32.518 and 31.729 km, before it trains. No further decision is added.

Not verified, at the run:

- Label quality at the new stations. AS237 (Ashgabat) has rung 0 RMSE 4.4
  MHz on validation, 6.9 in 2014, where 61% of its daytime (10 to 14 LT)
  foF2 is below 2 MHz, which is not physical at solar maximum. A
  label-only screen over 2010 to 2022 finds 6 of 827 station-years with
  more than 5% of daytime foF2 below 2 MHz, 4 above 20%: AS237 2014 and
  2015, KB548 2014, TK356 2014. All are SAO-placed stations. They stay in
  the unscreened numbers; D19 then screened them.
- The median distance from a held-out station to the nearest training
  station is 708 km; the station axis here is rung 1 only and says nothing
  yet about the network's transfer.
