# State

Updated 2026-12-02 00:06 MST.

## Baseline

E004 measured rungs 0 to 3 on the frozen splits, E005 trained the first
network on the year split, E008 the first on the storm split, and E010 the
first scored at stations it never trained on. These are
medians of per-station RMSE, foF2 then hmF2; the network line is the median
seed of 3. The bar for each split is marked. E010's line is on the year
test hours, each station scored by the fold network that never saw it, so
its bar is rung 0 there (D7, D15).

| Rung | Year test | Storm test | Station folds |
|---|---|---|---|
| 0 PyIRI as shipped | 1.094 MHz, 30.6 km | 1.499, 40.2 | 1.049, 30.8 (bar) |
| 1 global offset | 1.104, 31.6 | 1.441, 39.5 | 1.027, 31.1 |
| 2 per-station offset | 1.060, 30.1 (bar) | 1.480, 39.8 (bar) | not fittable |
| 3 per station and local time | 1.022, 28.2 | 1.444, 39.0 | not fittable |
| 4 IRTAM | not measured | not measured | not measured |
| E005 network, variant D | 0.851, 27.281 | not read out | not measured |
| E008 network, D12 inputs | by class only | 1.176, 31.664 | not measured |
| E010 network, station held out | 0.900, 29.695 | not read out | not measured |

The forward operator check passes on 2026-11-30: foF2 3.32e-15, worst of six
parameters 4.20e-15 on B1, against a limit of 1e-10. On 2026-12-01 the
check gave 1.60e-15 at worst and all 23 tests pass. Two
machines have run this project. One runs Python 3.11.18 and torch 2.14.1 and
ran E005 to E007; it holds their models. The other runs 3.13.5 and torch
2.14.0, without the conda environment, and ran E008 to E010 and the E005
re-run. The 2026-11-22 check there gave foF2 2.49e-15.

On the G1 storm split (D13), E009's network has median 0.945 MHz and
28.70 km against PyIRI's 1.190 and 33.95 on the 58 held-out G1 storms.

## Last result

Report figures, 2026-12-02, by the user's request. `scripts/report_figures.py`
writes four plain-language figures to `report/figures/` from saved results,
training nothing: E011's history sweep, E013's index ablation, E017's
scorecard, and a station map. The map replaces E010's for the report: E010's
map is accurate for E010 (positions match v4, 43 of 49 reproduces) but E014
and E017 superseded its high-latitude reading, so the new one shows E017's
held-out foF2 share at the 48 test stations (45 beat PyIRI; losers Jang
Bogo, Lualualei and Casey), shaded 1,500 km around the 103 training
stations, E017's pre-set band edge: left out, 38 of 39 stations within
it beat PyIRI, 7 of 9 beyond. Every number shown reproduces the records.
Two more were added the same day: `report_network.png` (structure, from
the release manifest) and `report_dataset.png` (v4 after D19's screen:
4,705,239 foF2 hours in training, validation and test, 3.5 million
hmF2, 260 storms).
Also `report_distance.png`, the report version of E010's distance
figure from E017's data: held-out foF2 share by distance band, the reason
for the map's 1,500 km shading.
The brain's record figures are unchanged.

E014, run 2026-11-30: transfer to high latitudes once nearby high-latitude
stations train, on D16's `splits/v2.json` (59 stations). The hypothesis
holds in every seed. Held out, Gakona's foF2 share rises from about -0.34
to +0.15 (Eielson at 273 km now trains) and Tromso's from about -0.38 to
+0.21 (Kiruna at 197 km); both now beat PyIRI and sit inside E012's
mid-latitude interval. Added stations with a neighbour within 300 km
(Eielson, Murmansk, Sodankyla) transfer at 0.28 to 0.32. The polar cap
stays poor: Thule 0.09, Jang Bogo -0.29. Mid latitudes are unharmed
(median delta +0.002). The control, Jang Bogo, also moved (foF2 +0.33,
hmF2 -0.52), so part of the gain may be a general high-latitude change
rather than proximity. V1 reproduced E010 to 2e-14. So E012's shortfall
is mostly coverage. See `experiments/E014_highlat_transfer.md` and its
figure.

E013, run 2026-11-30: which geomagnetic index carries the storm skill, on
the 58 held-out G1 storms, by the user's request. Symmetric rule, the
user's choice. Result mixed: any one index alone keeps most of what the
three add together on foF2 (Kp 0.76, Dst 0.77, AE 0.83), yet each is
needed, since dropping any one costs about a tenth of the skill at 31 to
44 of 49 stations in every seed. By phase (reported): Kp or AE alone carry
the first day after the peak, where Dst is not needed, and Dst matters most
in recovery. On hmF2 AE matters most. Validation loss is lowest without
Dst, which disagrees with test. So D12's inputs stand; a Kp and Dst
network without AE keeps about 0.89 of the foF2 storm skill and 0.74 of
hmF2's. Arms D and NG reproduced E009 exactly. See
`experiments/E013_index_ablation.md` and its figure.

E012, run 2026-11-30: latitude regime against distance in E010's
transfer, by the user's request. Exploratory; it reads `data/e010` and
trains nothing. Both hypotheses hold. H1: within the 42 mid-latitude
stations the held-out foF2 share falls with distance, Spearman -0.395,
p 0.0096, and in each seed. H2, weak: all 3 high-latitude stations
(Gakona, Tromso, Jang Bogo) fall below the mid-latitude line's 95%
prediction interval, in every seed, 0.57 below the line by a bootstrap fit.
The network trained on all 49 does not fall below there, so the shortfall
is about transfer, not stations it cannot correct. The low band is
consistent with distance; only Hainan falls below. Eastern Australia and
New Zealand gain little held out (median 0.08 against 0.31) partly because
PyIRI is already better there. So E010's 2,000 km reach is a mid-latitude
result, and at a new high-latitude site the network is worse than PyIRI.
See `experiments/E012_latitude_regime.md` and its figure.

E011, run 2026-11-30: driver history during storms, by the user's request.
Inconclusive. On the 58 held-out G1 storms, the 3-day network beats D12's
1-day network on foF2 at 30, 20 and 37 of 49 stations (31 needed in 2 of 3
seeds). One day beats the latest values alone at 40, 43 and 33. In the
recovery phase, 24 to 72 h after the Kp peak, where longer history was
expected to help, 3 days beats 1 at 29, 20 and 35, and 1 day's median
share is the higher in 2 of 3 seeds. hmF2 is refuted overall and in every
phase. Validation loss is lowest for 1 day. So D12 stands for storms too,
and the final model keeps 61 inputs. Seed spread (up to 20 stations in a
paired count) is as large as any window effect. See
`experiments/E011_storm_window.md` and its figure.

E010, run 2026-11-22: the correction transfers to stations held out of
training. The hypothesis holds, 3 of 3 seeds. Trained on the other 4 station
folds and scored on the held-out fold in 2014 and 2019, the network beats
PyIRI on foF2 at 43 or 44 of 49 stations, median 0.895 to 0.900 against
1.094 MHz, removing 0.28 to 0.30 of PyIRI's MSE at the median station. It
keeps 0.86 of the gain of the same network trained on all 49. The gain
falls with distance to the nearest training station (Spearman -0.56):
median share 0.44 under 500 km, about 0.30 out to 2,000 km, 0.17 beyond,
where only 5 of 9 stations gain. G1 storm hours pass too, 43 of 48. hmF2
transfers poorly: inconclusive at 27 to 29 of 47 (30 needed), share 0.05
against 0.13 when seen. The far losers are polar, auroral and equatorial
sites, so distance and latitude regime are confounded (exploratory). The
seen arm reproduced E008 exactly. See `experiments/E010_station_transfer.md`
and its figure.

E009, run 2026-11-18: a network that treats Kp G1 events as storms, by the
user's request. A second storm split, `splits/g1_v1.json` (D13), holds out
58 of 175 G1 events for test and 30 for validation, by v1's rules. The
hypothesis holds, 3 of 3 seeds: on the held-out G1 storms the network beats
PyIRI on foF2 at all 49 stations in every seed, median 0.94 to 0.96 against
1.19 MHz, removing 0.31 to 0.33 of PyIRI's error, and beats every offset
rung. hmF2 holds at 47 or 48 of 48. Without Kp, Dst and AE it removes 0.18
to 0.19. E008's storm-split network is the Dst counterpart, removing 0.32
to 0.35 on its 8 held-out Dst storms; the two are reported side by side,
not compared, since their training hours differ. See
`experiments/E009_g1_storms.md` and its figure.
The user then decided D14: from E010 on, a storm is a Kp G1 event or
larger, and the storm split is `splits/g1_v1.json`.

E005 re-run, 2026-11-18, in a parallel session (commit afacded): the frozen
E005 protocol repeated into `data/e005_rerun` with per-epoch loss curves.
Every check, RULE and HYPOTHESIS line matches the original; per-station
values differ by at most 1.1e-5 on Python 3.13.5 and torch 2.14.0. See the
addendum to `experiments/E005_first_network.md` and
`experiments/training/E005_year.png`.

E008, run 2026-11-18: how much drivers help by activity class. The user
asked for it, and it ran before the transfer experiment, now E010. On foF2
the network removes the same share of PyIRI's error, about 0.35, in G1
storm windows (Kp 5 or more) as in quiet hours: H1 found no significant
difference, 25, 19 and 22 of 48 stations. On hmF2 the share is larger in G1
windows, 0.17 against 0.13. H2 holds, 3 of 3 seeds: a network trained on
the storm split beats PyIRI on foF2 during the 8 test storms with Dst at or
below -100 nT at 45 or 46 of 47 stations, median 1.18 against 1.50 MHz, and
beats rungs 2 and 3 too. The geomagnetic indices carry the storm skill:
without Kp, Dst and AE the storm share falls from 0.34 to 0.08 to 0.14. In
the year split, that network's test loss climbs steeply after its best
epoch while validation barely moves. See
`experiments/E008_activity_classes.md`, its figure, and
`experiments/training/` for loss curves. Its addendum notes that it read G1
and Dst storms from different networks, so it did not compare the two storm
definitions on equal terms; E009 answers the user's question instead.

E007, run 2026-11-17: driver history adds skill, 3 of 3 seeds. The 3-day
window beats the latest values alone at 41, 47 and 46 of 49 stations on foF2.
The latest values keep 75% of the 3-day gain (R_0 0.746) and still beat rung
3 at 43 stations. The first day of history brings almost all of the rest:
1 day beats latest at 44 or 45 stations, and 1, 2 and 3 days remove 0.35 to
0.39 of PyIRI's foF2 MSE. Days 2 and 3 add little and not consistently.
Validation losses tie 2 and 3 days. The user then decided D12: from E008
on, networks use the 1-day window, 61 inputs. See
`experiments/E007_driver_window.md`.

E006, run 2026-11-17: E005's gain is mostly driver skill, with a smaller,
significant seasonal term. Without day-of-year the network keeps R_D = 0.840
of the full network's foF2 MSE reduction (cut 0.8, so the hypothesis holds,
narrowly; one seed gave 0.743). Day-of-year alone keeps 0.30. Drivers alone
still beat rung 2 at 48 of 49 stations and rung 3 at 47 or 48. Adding
day-of-year beats drivers alone at 37, 47 and 44 of 49 stations. In 2014, the
high-flux year, the driver share drops, to 0.45 on hmF2. Arm F reproduced
E005's medians exactly. See `experiments/E006_season_drivers.md`.

E005, run 2026-11-17: the hypothesis holds, 3 of 3 seeds. On foF2 the network
beats rung 2 at 47, 48 and 48 of 49 stations, median 0.839 to 0.852 MHz
against 1.060. It removes 37% to 39% of PyIRI's foF2 MSE at the median station,
where rung 3 removes 13%, and it beats rung 3 at 46 to 48 stations. hmF2 holds
too, at 43 or 44 of 47. It holds in each test year, including 2014, whose
solar flux is above every training year. Only GA762 Gakona loses on foF2.
Every test station also trained in other years, so this is not transfer. See
`experiments/E005_first_network.md` and its figure.

E004: fixed offsets explain little of PyIRI's error. Even rung 3, an offset per
station and local-time hour, removes 12.7% of foF2 MSE and 7.9% of hmF2 MSE at
the median station on the year test. On storms a station's own offset does worse
than the global one, and every rung's median sits inside rung 0's interval from
8 test storms. See `experiments/E004_baselines.md`.

Sessions of 2026-11-16 and early 17. Decided D11: the model is a
nowcast with near-real-time inputs only, and forecasting is out of scope, after
a subagent review of real-time sources (latencies and sources are summarized in
D11). Pre-registered and froze E005 on the year split, and wrote and
smoke-tested its script. The crossed station design moved to E006, then to
E007 and E008 as the season ablation and the window sweep took those
numbers.

E003 triggered the D8 fallback: 8 IRTAM-free stations against a threshold of 10,
so the main station result is leave-station-out over 5 folds. E002 measured
PyIRI's foF2 error decorrelating with an e-folding length of 1,936 km.

Data: labels for all 49 usable stations, 2010 to 2020, 479 station-years,
255 MB. GAMBIT lists for 2015. Splits frozen in `splits/v1.json`: year test 2014
and 2019, val 2017; 26 storms, 8 test and 5 val; 5 station folds, co-located
instruments kept together (D10 addendum). A second storm split,
`splits/g1_v1.json` (D13): 175 Kp G1 events, 58 test and 30 val.

## Next action

Research release v1, 2026-12-01 (`notes/release_plan.md`): steps 1 to 6
are done and uncommitted. `models/v1/` holds E016's 5 seen networks
unchanged with `manifest.json` (`scripts/package_release.py`);
`model.load` checks the hashes and `predict` applies the manifest's hmF2
fallback by default; `python -m iricoeff.model` predicts from the shell;
`MODEL_CARD.md` and a README section describe it. Training reached a
trailing F10.7 of 157.3 sfu and a daily F10.7 of 257 (test days to 413).
Committed in 4448962 and ee2c5ab. The snapshot is already on GitHub
(release `data-v4`, sha256 matches the local file). Left: a local tag
`v1.0`, and pushing, only when the user says so. No license is needed while the repository stays private (the
user, 2026-12-01).

E018 follow-up, same night: step 1, the source check
(`scripts/compare_giro_noaa.py`, cut points in its docstring, PQ052,
MHJ45, GA762, IC437, EA653 in March and May 2024), is written and
dry-run on NOAA data, which gives exactly 0 difference. Its real run
stalled on GIRO guest access, which answered every query from 23:38 MST
with "STATUS: ERROR (Database connection error)"; cancelled at 23:53 MST
with no data fetched. The plan's earlier
picks JR055, EB040 and AT138 have no 2024 NOAA labels. E018's record now
has a GIRO data section and a power floor (5 stations with 100 hmF2
hours above 157 sfu), written before any 2025 label was fetched.
`fetch_giro` now keeps each month as it arrives, so a stopped fetch
resumes, and has 3 offline parser tests. The 2025 and 2026 fetch (about
850 requests) is not started: on guest access it is unlikely to finish,
so a GIRO account (Ivan_Galkin@uml.edu) is the practical route. The user
is not requesting one for now (2026-12-01), so E018 waits on guest access.

Next: the source check once GIRO answers, then E018 steps 2 to 5.

Earlier entries follow.

The user's plan for the final model, recorded 2026-11-30. Each step needs
its own go-ahead and, where marked, a decision in `decisions.md`.

Progress, 2026-12-01: D17 settles steps 1 and 2's choices (test 2023
and 2024, validation 2017 and 2001, stations by data volume, snapshot as a
GitHub release attachment). The fetch layer is fixed (429s retried).
`data/drivers_full.parquet` covers 2000 to 2024 with AE throughout.

- Labels: `data/labels_full/` holds 1,058 station-years at 114 stations,
  534 MB, fetched 2026-11-30 to 12-01 with no failed downloads. Of the
  1,653 listed station-years, the rest have no daily data on the mirror.
  It holds 250,555 of the 254,290 day directories NOAA lists (98.5%).
  `scripts/check_label_days.py` flagged 44 short station-years; of 186
  sampled missing days, 183 are files with headers and no soundings and 3
  (MZ152 2012) repeat another day's records. So nothing needs refetching.
  The check's probe now counts data lines, not file size.
- Headers: SL051, OS768 and SN437 have no daily files, so the two header
  mismatches never enter the data. BD840 is a second Boulder instrument
  6 km from BC840 (foF2 r 0.96 to 0.99, mean difference 0.2 to 0.6 MHz),
  kept as its own station in BC840's fold. TMJ20 and TZJ2J share a
  position and have disjoint years; TZJ2J has 54 training hours and is
  left out.
- Splits: `splits/v3.json` (`scripts/make_splits_v3.py`) admits 103
  stations, folds of 19, 22, 17, 19 and 26 (v2's folds kept, 44 stations
  added by D16's farthest-nearest rule, co-located ones with their twin).
  11 are left out under 500 training hours. foF2 hours: train 3,919,055,
  validation 364,475, test 448,431. 490 G1 events over 2000 to 2024
  (train 394, val 49, test 47). Fold 5 is the largest, since the rule
  sends isolated new sites to the fold with the most room.

- D18, 2026-12-01: NOAA's daily files barely exist before 2010 (31 of 532
  listed station-years in 2000 to 2009), so the final dataset is 2010 to
  2024 and validation is 2014 and 2017. `splits/v4.json` keeps v3's 103
  stations and folds: foF2 hours train 3,487,360, validation 783,657,
  test 448,431; 260 G1 events (train 181, val 32, test 47). v3 is unused.
- E015 re-baselined on v4, scored on validation only, with D19's screen:
  rung 2 beats rung 0 at 64 of 84 stations on foF2 (hypothesis holds).
  Bars: rung 2 1.077 MHz and 31.73 km, rung 0 1.125 MHz on the held-out
  folds. Pins: rung 0 and 2 validation medians 1.125 and 1.077 MHz,
  32.518 and 31.729 km.
  `scripts/final_data.py` loads the final dataset with test labels blanked
  and caches it in `data/final/`.
- D19 screens station-years with more than 20% of daytime foF2 below
  2 MHz; it drops AS237 2014 and 2015, KB548 2014 and TK356 2014, none in
  the test years.

- D20 sets the final model; E016 trained it (5 seeds) and its 5 fold
  networks (3 seeds each) in 39 min. On validation it beats rung 2 at 80
  of 84 stations on foF2, median 0.866 MHz against 1.077, removing 0.38
  of PyIRI's MSE; a never-seen station keeps 0.34. Every secondary holds.
  These are validation numbers and somewhat optimistic.
- E017, the scorecard, is written and smoke-tested on the validation
  years. It has not read the test years.

- E017 scored the final model once on the test years 2023 and 2024. It
  beats rung 2 at 47 of 48 stations on foF2, median 1.088 MHz against
  1.324 (PyIRI 1.430), removing 0.30 of PyIRI's MSE; never-seen stations
  keep 0.27. Storms 0.37, the May 2024 storm 0.61, F10.7 of 200 or more
  0.53. Weak spots: hmF2 in 2024 (worse than PyIRI at the median station;
  PyIRI is 3.9 km too high and the model lowers it to 3.3 km too low,
  likely extrapolation beyond the training flux range, E017 exploratory) and the polar cap (2 stations, the never-seen network
  worse than PyIRI).

- After E017 (2026-12-01): the user chose a research release only. D21:
  ship E016's model with a fallback to PyIRI's hmF2 above a trailing
  81-day F10.7 of 157 sfu. `src/iricoeff/model.py` (prediction at any
  location, tested against the training scripts) and
  `notes/release_plan.md` are committed (9ac2ed2). The data snapshot
  `data/release/data-v4.tar.gz` is built (local, not uploaded). The NOAA
  mirror stops in late 2024; a probe found GIRO's `fastchar/getbest`
  serves 2025 and 2026 at 39 stations (`notes/data_sources.md`). E018,
  retraining through 2024 and testing on that data, is parked as a
  follow-up.

Next: research release v1, steps 1 to 7 of `notes/release_plan.md`:
package `models/v1` with a manifest and the fallback as default, a
command-line entry point, `MODEL_CARD.md`, the README, bookkeeping, then
the user's snapshot upload and a local tag. Then, only if the user asks,
E018 per the plan's follow-up section.

Uncommitted at the handover (2026-12-01): D21 rewritten in
`brain/decisions.md`; `notes/release_plan.md` and `notes/data_sources.md`
updated; this file; the parked E018 drafts
(`brain/experiments/E018_release_model.md`,
`scripts/e018_release_model.py`, `--version 5` in
`scripts/make_splits_v3.py`); `src/iricoeff/fetch_giro.py` (untested).
`data/drivers_v5.parquet` (OMNI2 to 2026) is local, as is all of `data/`.

1. Lock a final test set first, before any new data is fetched or looked
   at (decision, like D10). 2014 and 2019 are used up: every record read
   them, and D12 was chosen after E007's test numbers. Candidates: cycle
   25's maximum, for example 2023 and 2024, at all stations, plus some
   newly placed stations kept out of all training. Scored once per final
   version, never used for a choice.
2. Build the final dataset in one clean fetch (decision, new snapshot):
   - Fix the fetcher so an HTTP 429 is retried, not saved as a missing
     day, and check every station-year against NOAA's day listings.
   - Refetch the 17% of days missing from `data/labels` (Known data
     traps).
   - Extend the years to 2000 to 2024, which adds cycle 23's and cycle
     25's maxima and the 2003 and May 2024 storms. The mirror holds 39 to
     86 stations a year from 2000 to 2021, 46 to 61 in 2022 to 2024. Needs
     the drivers extended past 2021, the loaders' 2010 to 2020 range
     widened, and a check that OMNI2 has AE for those years; if not, E013's
     Kp and Dst fallback.
   - Add stations: v2's 10 high-latitude ones, unplaced ones placed from
     SAO headers (16 have 9 or more years), and placed ones with fewer than
     9 years admitted by data volume as in D16. Co-located codes fold
     together by D10's 20 km rule.
   - Re-baseline: rerun E004 on the new data and pin the new check numbers.
     Earlier records stay valid as run on data-v1; new records name their
     data version.
3. Settle the model (decision):
   - Inputs: Kp, Dst and AE (E013), F10.7, the trailing 81-day mean and
     day of year. Without AE it keeps about 0.89 of the foF2 storm skill.
   - History: D12's 1-day window (E007, E011).
   - Architecture: the MLP, unless the CNN and storm-stage experiment
     beats it. That is E3's untried rungs, hand-built stage features and a
     dilated 1-D CNN over 72 h, on the G1 split, by phase, with 5 seeds.
     Proposed, not yet ordered; it would run before the final model.
   - Seeds averaged, or chosen by validation loss.
   - High latitudes: E014 found nearby high-latitude stations fix the
     held-out loss in the auroral zone. A PyIRI fallback, if any, is for
     the polar cap and for high-latitude sites far from any training
     station, not all of QD 60 degrees and above.
   - Truncation stays lmax 8 unless the sweep (open question 6) runs.
4. Re-check the close results on the new data: E011 (inconclusive) and
   E013 (Dst needed at exactly 31 of 49 in one seed).
5. Score the final model once on the locked test set: median per-station
   RMSE and share of PyIRI's MSE removed, foF2 and hmF2, with bias;
   against PyIRI and the best offset rung (the user dropped the IRTAM
   comparison on 2026-11-30); by quiet and storm, storm phase, solar
   activity, latitude band, day and night, seen stations and new sites
   (leave-station-out). Versions compared by paired station counts and
   bootstrap intervals over storms, 3 or more seeds. A second score with
   real-time indices (GFZ nowcast Kp from 2019) gives the operational loss.

Order: 1, then 2, then the CNN experiment and the re-checks if wanted,
then train the final model, then 5.

Queued, no order set:

- Why hmF2 does not transfer: its seen gain is mostly station-specific.
- Why GA762 Gakona loses, seen (E005) and held out (E010).
- More inputs: OMNI2's solar wind speed and IMF Bz lead Dst by about an
  hour and are near real time; not fetched.
- COSMIC radio occultation as a second label source, from 2006, global and
  over oceans. A different instrument, so it needs a decision on mixing
  label sources.

## Known data traps

- `data/labels` is missing about 17% of the days NOAA lists: 21,309 of
  123,995, in 117 of 479 station-years at 40 stations, measured 2026-11-30.
  The fetch dropped days NOAA throttled with HTTP 429 and then skipped
  those years as cached; 20 of 20 sampled missing days exist on NOAA. All
  records E001 to E014 used the labels as they stand, so they agree with
  each other, but on about 83% of the available days. Refetching would
  change the numbers every check is pinned to (E002's n, E004's medians),
  so it needs a decision. Details in trap 5 of `notes/data_sources.md`.
- The stored `f107_81` in `data/drivers.parquet` uses `min_periods=81`, so each
  missing F10.7 day blanks 81 days: 5,832 hours in 2010 to 2020. It is also
  centered, which D11 rules out as an input. Compute the trailing mean from
  the daily column with `min_periods=60` over the full 2009 to 2021 file,
  which leaves no gap. E005 does this; the fetcher is unchanged.

## Open questions

1. Is the mean residual's solar dependence solar or seasonal? E006 gives a
   first answer for the network: drivers carry about 84% of its foF2 gain and
   day-of-year about 30%, overlapping by about 14%. Which drivers, and whether
   F10.7 acts as a solar-cycle clock, is still open.
2. Where do storm effects show? They change sign with latitude and local time,
   so E001's global linear fit cannot see them. Per-station or per-latitude-band
   regressions on Dst and Kp would.
3. The Dst storm split is thin: 485 validation hours from 5 storms, and
   E004's storm intervals overlap across all rungs. Under D14 the storm split
   is the G1 one, with 2,865 validation hours from 30 events and 58 test
   events, which answers this for later records. Why a station's own offset
   does worse than the global one during Dst storms is still open.
4. Coordinates for the unplaced stations: answered 2026-11-30 from SAO
   file headers (`scripts/probe_unplaced.py`, output
   `data/sao_coords_unplaced.json`). 44 of 55 codes with data since 2000
   placed, 11 had no readable SAO file. Polar cap: Casey (CW46O, QD -81,
   21 years), Scott Base (SQ67Q, QD -80, 19 years, about 360 km from Jang
   Bogo), Longyearbyen (LG178, QD 75, 6 years), Davis (1 year). Also
   Mawson, Dikson, and long Russian, Japanese, Chinese and Australian
   records. Not yet checked: SL051's header names RL052 and OS768's names
   SN437; BD840 sits with BC840 and TMJ20 with TZJ2J (co-located); Russian
   headers give whole degrees.
5. What does the literature still change? Alford-Lago et al. 2025, arXiv
   2502.15093, reportedly forecasts foF2 24 h ahead with a transformer against
   PyIRI, at 0.60 MHz against PyIRI's 1.34. That PyIRI figure equals E002's
   pooled 1.344, so check the paper before adding it to `notes/prior_art.md`.
   It also feeds in past ionosonde observations, which this project never
   does. The Vesnin 2014 thesis has a section
   on the spatial limit of assimilative maps, which bears on E002, but its host
   refused the connection. A 2020 JASTP paper, "Improving the ionospheric model
   accuracy using artificial neural network", is reported in search results to
   map IRI spherical-harmonic coefficients to GIM coefficients. Its full text
   returned 403. A summary pass over the 2026 deep learning review found no work
   on transfer to held-out stations.
6. Which truncation? A decorrelation length near 1,900 km falls between lmax 8,
   which resolves about 2,200 km, and lmax 13, about 1,400 km. E005 uses lmax 8
   by the user's choice on 2026-11-16; the sweep is a later record.
7. Does short-range coherence hold at low latitudes? E002 has only 2 low-latitude
   pairs under 1,000 km.
8. Which F10.7 does PyIRI expect? OMNI2's F10.7 is adjusted to 1 AU, not
   observed, which removes a yearly swing of about 7%. D1 feeds that column
   to PyIRI. Whether PyIRI was built on adjusted or observed flux is not
   checked; `../PyIRI` and its references would say. The network matters
   less here, since day-of-year can absorb a yearly pattern. (The old
   question 8, OMNI2's time convention, was answered on 2026-11-18: D11's
   timing is exact. See D11's second addendum.)
9. How much does the model degrade on real-time indices? GFZ has archived
   nowcast Kp since 2019, a test year, so Kp skew is measurable. No archive of
   real-time Dst or AE covers 2010 to 2020. OMNI2's AE for 1990 to 2020 is
   itself provisional, not final, so every training year of AE is
   provisional; Dst is final through 2020.
10. Answered by D19 on 2026-12-01: station-years with more than 20% of
   daytime foF2 below 2 MHz are dropped (4 of 827; trap 7 in
   `notes/data_sources.md`).

Open questions 1, 2, 3 and 5 in `notes/method.md` also stand. Its question 4,
geomagnetic against solar, has a first answer in E001, and its question 5,
day-of-year as an input, is settled for E005 by the user's choice.

## Known errors

None open. On 2026-11-18 the Status section of `notes/method.md` was
replaced by a pointer here, and the docstring of `fetch_drivers.py` no longer
says IRI keys on the 81-day mean.
