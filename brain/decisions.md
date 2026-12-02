# Decisions

Each entry gives the decision, its evidence and its scope. Reopen one only with
new evidence.

## D0: speed is not a contribution of this project

Result: much of PyIRI's runtime is repeated basis and coordinate work rather
than inherent model cost.

Decision: do not claim speed as a contribution. The contribution is spatial
transfer. Build on a cached forward operator rather than calling PyIRI per
record.

Evidence: measured 2026-11-02 with cProfile on `IRI_density_1day` for 2015-03-17
at F10.7 = 120.

- Global run, 2,701 points by 24 times by 182 altitudes: 13.1 s unprofiled, 13.9
  s profiled. `real_SH_func` takes 5.95 s, `EDP_builder_continuous` 4.35 s, the
  contraction 3.10 s and `Apex` 2.70 s. These overlap, since about 2.3 s of
  `real_SH_func` runs inside `Apex`.
- In the same run, 23,106 scipy special function calls take 3.77 s and 46,212
  `factorial` calls take 0.65 s, together 32% of the profiled total.
- Station run, 80 stations by 96 times by 1 altitude: 4.23 s unprofiled. Under
  cProfile, which inflates Python-heavy code, `Apex` takes 5.97 s of 6.87 s. It
  is called 192 times, twice per time step. The same run at 129 stations takes
  5.26 s.
- `basis.build` at 80 stations by 96 times at lmax 29 takes 1.97 s, and each
  `evaluate` takes 8 ms. The operator depends on the month and UT grid, not the
  day.

The first profile is in `../IRIsurrogate/PLAN.md`, section 11, a file git
ignores in that repository. The re-measurement reproduces its 46,212 calls and
is close on its other times, except the profile builder at 4.35 s against 3.5 s.
Its 4.19 s per day matches 80 stations, as section 11 says, and not 129, as
section 8 says.

Scope: one day, one F10.7 value and random station positions, on one arm64 Mac
with Python 3.13, numpy 2.2.6 and PyIRI 0.1.7. The 8 ms covers two parameters at
both solar anchors, with no solar interpolation or profile builder, so it is not
like-for-like with `IRI_density_1day`. Nobody has removed the repeated work, so
the achievable speedup is inferred. This says nothing about accuracy or
transfer. The profiling script was not committed.

## D1: PyIRI as shipped means IRI_density_1day with daily F10.7

Decision: the baseline and every residual use `IRI_density_1day`, fed the day's
F10.7 as PyIRI's year-run tutorial does. `basis.predict_day` reproduces it by
blending the two monthly operators `basis.months_for_day` names.

Evidence: a single monthly operator matches `IRI_density_1day` only on day 15.
On days 3 and 28 of March 2015 at the 20 spread stations the gap reached 1.37
MHz in foF2 and 54 km in hmF2. `basis.verify_day_against_pyiri` matches days 3,
15 and 28 to 2.3e-15, and a test guards it.

Scope: foF2 and hmF2 with URSI and SHU2015 coefficients, PyIRI 0.1.7.

## D2: the gate's least-squares fit is per timestamp at lmax 3

Decision: fit 16 spherical-harmonic coefficients to the residuals at each
timestamp, with no Fourier axis.

Evidence: with the 20 spread stations at one timestamp, the design matrix has
rank 16 at lmax 3 and rank 20 against 275 or more columns from lmax 4 up.

Scope: the gate only. It shows continent-scale structure and nothing finer.

## D3: the gate uses 2015

Decision: E001 uses calendar 2015.

Evidence: none measured. 2015 is in the declining phase near solar maximum,
holds the St Patrick's Day storm, and is the year the smoke tests use.

Scope: one year of one solar cycle, so the gate says nothing about solar
minimum.

## D4: the correction applies after solar interpolation

Decision: the network outputs one correction per parameter, added to PyIRI's
output after the month blend and the solar interpolation. Because the output is
linear in the coefficients, the prediction is shipped PyIRI plus the basis
times the correction.

Evidence: none measured. This halves the outputs, and the network already sees
F10.7.

Scope: the correction cannot reshape PyIRI's solar dependence except through
the F10.7 input.

## D5: the head has no Fourier axis

Decision: the head outputs spherical-harmonic coefficients only, 81 per
parameter at lmax 8 and 196 at lmax 13.

Evidence: at one timestamp and lmax 8 only 81 of the 891 Fourier by SH outputs
act independently, measured as rank 81 at 400 points.

Scope: the correction still varies with magnetic local time through the basis.
It cannot vary with UT at fixed drivers and fixed magnetic local time. E001
measures whether the fitted correction depends on UT beyond the drivers.

## D6: foF2 and hmF2 are each scaled by PyIRI's error spread

Decision: the loss is the sum of the two masked MSEs, each divided by the
variance of PyIRI's residual for that parameter on the training split.

Evidence: none measured. foF2 is in MHz and hmF2 in km, so an unscaled sum lets
hmF2 dominate. E001 reports both spreads for 2015.

Scope: the scale comes from training data only, never from test stations.

## D7: under leave-station-out the bar is PyIRI itself

Decision: on held-out stations the bar is PyIRI as shipped, which the transfer
radius already compares against. The per-station constant bias stays the bar
for the year and storm splits.

Evidence: a per-station bias cannot be fitted at a station the model never saw.

Scope: the baseline ladder in `objective.md` applies whole to the year and storm
splits only.

## D8: confirm the IRTAM split over a year before relying on it

Decision: before freezing splits, pull GAMBIT's foF2 and hmF2 station lists over
a year and keep the stations absent from all of them. If too few remain, the
main result is leave-station-out across all usable stations, and the IRTAM
comparison is secondary.

Evidence: at 2015-03-17T12:00, 12 of the 49 usable stations are in neither list.

Scope: E003 set the threshold at 10 before fetching and found 8 IRTAM-free
stations over 2015, so the fallback applies. The main station result is
leave-station-out across all 49 usable stations.

## D9: E5 is dropped

Decision: the project stops at E4. The notes no longer carry E5 material.

Evidence: `objective.md` never listed E5.

Scope: B0 and B1 remain out of scope, which keeps the SAO route optional.

## D10: three separate splits, by station, year and storm

Decision: each shift axis in `objective.md` is its own split with its own train,
validation and test sets, frozen in `splits/v1.json` by `scripts/make_splits.py`
and applied through `iricoeff.splits`. On every time axis a storm is never cut,
and training hours within 72 h of a held-out hour are dropped.

- Year: test 2014 and 2019, validation 2017, train the other 8 years of 2010 to
  2020. 2014 has the highest mean F10.7, 146 against at most 123 in any training
  year, so it tests solar extrapolation. 2019 is the deep minimum.
- Storm: the 26 storms of 2010 to 2020 with Dst at or below -100 nT, minima
  within 72 h merged. In time order every third is test (8) and every sixth of
  the rest validation (5), leaving 13 for training. A storm window runs from 24 h
  before the Dst minimum to 72 h after.
- Station: the headline test set is E003's IRTAM-free stations if there are 10 or
  more, otherwise empty under the D8 fallback. Validation is the 5 most spread of
  the remaining usable stations. For the transfer curve, all usable stations are
  also dealt into 5 folds in spread order.

Evidence: yearly mean F10.7 from OMNI2 is 70 to 146, highest in 2014. A year
split alone would leave 1 test storm, in 2014, and none in 2019. The 72 h gap
matches the longest context window planned for E3.

Addendum, 2026-11-11, before v1 was written: stations closer than 20 km, E002's
cut for co-located instruments, form one site and are held out or kept
together. A trial run had put WI937 and WP937, 8 km apart, in different folds,
and MA155 in validation with MO155, 2 km away, in training. Validation is
therefore 5 sites, 6 stations. Grouping uses positions only, no labels.

Scope: the objective expected 30 to 50 storms; at -100 nT there are 26, so storm
statistics rest on 8 test storms. From E010 on, D14 makes Kp G1 events the
storms and `splits/g1_v1.json` the storm split; this storm axis stays for
earlier records and for major-storm readouts. The validation year and folds are judgment
calls, and changing them means a new splits version, not an edit to v1.

## D11: the model is a nowcast, with inputs available in near real time

Decision: every network input must be available in near real time, so the
model can run as a nowcast. Forecasting at a lead time is out of scope. The
current sources all qualify (OMNI2's daily F10.7, Kp, Dst and AE, and
day-of-year), except the 81-day centered F10.7 mean, which needs 40 days of
future data. It is replaced by a trailing mean of the 81 days ending on the
current day, computed from the daily F10.7 column with `min_periods=60`. The
network trains on OMNI2's definitive index values.

Evidence: decided by the user on 2026-11-16, after a review of real-time
sources. Every input has an operational version, minutes to a day behind:
DRAO F10.7 daily, GFZ nowcast or SWPC estimated Kp, Kyoto quicklook Dst and
AE. Forecasting was set aside because its usual baselines, persistence and
27-day recurrence, need the target station's own past observations, which a
held-out station lacks, and because a lead time h plus a driver window W must
fit within the 72 h gap of D10. Over 2010 to 2020 the centered mean minus the
trailing one has SD 6.6 sfu, absolute 95th percentile 15.1 and maximum 22.5,
against an SD of 26.7 for the centered mean itself. The trailing mean leaves
no day missing in 2010 to 2020 when computed over the full 2009 to 2021 file.

Scope: inputs to the network only. Rung 0 stays D1, so E004 carries over, and
labels and storm windows are not inputs. The stored `f107_81` column and the
fetcher are unchanged; scripts compute the trailing mean. Within-day timing
was not decided and is unverified: OMNI2 repeats a daily F10.7 measured near
20 UT across all 24 hours, labels Dst and AE by the start of their hour, and
repeats Kp across its 3-hour block, so some hours may see up to 20 h, 1 h and
3 h ahead. Real-time Kp, Dst and AE differ from the definitive values the model
trains on, and AE quicklook is the weakest. That skew is not measured.

Addendum, 2026-11-17, before any network ran: within-day timing is decided
conservatively, for network inputs at label hour H. Daily F10.7 is the day's
value from 21 UT and the previous day's before, and the trailing 81-day mean
ends on that same day. Kp is the last completed 3-hour block, the OMNI2 row at
hour 3 floor(H / 3) - 3. Dst and AE are the OMNI2 row at hour H - 1. Chosen by
the user before OMNI2's time convention was checked: if OMNI2 labels hours
otherwise, these inputs are an hour stale but still causal. Rung 0 stays D1.

Addendum, 2026-11-18: OMNI2's time convention is checked, and the inputs
are neither ahead nor stale. Its format document says a row at hour H
averages H:00 to H+1:00, so rows H - 1 end at H. Kp repeats over blocks
starting at 00, 03, 06 UT, so row 3 floor(H / 3) - 3 is the last completed
block. F10.7 is measured near 20 UT and repeated from 00 UT of its day, so
the 21 UT switch is needed and sufficient. The convention is stated for the
file as a whole, not for Kyoto's Dst and AE in particular. Details in
`notes/data_sources.md`.

## D12: networks use a 1-day window of index history

Decision: from E008 on, a network's driver inputs are E007's arm W1: the
latest value of each index and the day before it. That is daily F10.7 for
days d* and d* - 1 (2 values), the trailing 81-day mean (1), Kp for the last
completed block and the 7 before it (8), Dst and log(1 + AE) for rows H - 1
to H - 24 (24 each), and day-of-year as sine and cosine (2), 61 inputs in
all. Timing stays as D11's addendum.

Evidence: decided by the user on 2026-11-17, after E007's test results. In
E007 the first day of history brought almost all of history's gain: W1 beat
the latest values alone at 44 or 45 of 49 stations in every seed, and removed
0.350 to 0.370 of PyIRI's foF2 MSE against 0.367 to 0.387 for 3 days. The
cost is small but measurable: 3 days beat 1 day at 44 and 42 of 49 stations
in seeds 1 and 2 (21 in seed 0), and validation loss is 1.522 for W1 against
1.503 for W3 at the median seed. In return W1 has 61 inputs rather than 175,
and needs only 24 h of near-real-time index data, which narrows exposure to
gaps in quicklook Dst and AE (D11).

Scope: the default input set for training networks, starting with E008. It
does not close E3. E3's remaining rungs, the storm-time readout and the
time-aware architectures, still compare window lengths, and a record may use
a longer window when that comparison is its question. E005 to E007 stand as
run with 3 days. Each new record fixes its own hour set and standardization in
its pre-registration: hours missing any of the 61 inputs are dropped, so the
hours may differ slightly from E005's, which required all 175.

## D13: a second storm split, with Kp G1 events as the storms

Decision: `splits/g1_v1.json`, written once by `scripts/make_splits_g1.py`,
holds a storm split built by v1's rules with Kp G1 events in place of Dst
storms. A G1 event is a run of 3-hour blocks with Kp of 5 or more, its peak
the first hour of the highest block, peaks within 72 h merged. Its window is
v1's, 24 h before the peak to 72 h after, with v1's 72 h gaps, and v1's own
`storm_split` deals the 175 events of 2010 to 2020 into 87 train, 30
validation and 58 test. Events are listed train, then validation, then test,
so no training window overwrites a held-out one. It is read through
`iricoeff.splits.time_labels(spec, "storm", hours)`, like v1.

Evidence: decided by the user on 2026-11-18, who wants one network that
treats G1 events as storms and one that treats Dst storms as storms, each
judged in its own field (E009). E008 had read G1 windows only on the year
split. Counted from Kp alone: 76,178 train hours, 2,865 validation, 5,626
test and 11,763 gap, against v1's 93,299, 485, 776 and 1,872. No held-out
window loses an hour.

Scope: an addition, not a change to v1, which stays the Dst storm split.
Results on the two storm splits are not comparable with each other: they
differ in training hours as well as in the storm definition.

## D14: a storm is a Kp G1 event or larger

Decision: from E010 on, a storm is a G1 event as D13 defines it: a run of
3-hour blocks with Kp of 5 or more, its peak the first hour of the highest
block, peaks within 72 h merged, with a window from 24 h before the peak to
72 h after. The storm split is `splits/g1_v1.json` (D13), whose rung 2 is the
storm bar under D7. Storm readouts, storm-against-quiet comparisons and
superposed epochs use G1 events and align on the Kp peak. Quiet time is
outside every G1 window with Kp below 5, as E008 defined it.

Evidence: decided by the user on 2026-11-18, after E009. There are 175 G1
events in 2010 to 2020 against 26 storms with Dst at or below -100 nT, so the
G1 split tests on 58 events rather than 8. On them E009's network beat PyIRI
on foF2 at all 49 stations in every seed, and its 95% intervals stayed clear
of zero for both arms, where the Dst split's F10.7 and day-of-year arm
reached below zero (E008). E008 found that on foF2 the network's share of
PyIRI's error is the same in G1 windows as in quiet hours.

Scope: G1 windows cover 17% of hours, against 2.6% for v1's Dst windows, so
most storms are now moderate ones. The v1 Dst split stays frozen and is not
retired: E004's and E008's storm results stand on it, and a record may read
out major storms (Dst at or below -100 nT) on it when that is its question.
The year split is unchanged; its storm-window rule still uses v1's Dst
storms, because changing it would change every year-split result from E004
on. D10's storm axis applies to records before E010.

## D15: leave-station-out runs on the station folds crossed with the year split

Decision: the transfer test (E010) trains one network per station fold of
`splits/v1.json`, on the other 4 folds' stations in the year split's train
years, early-stops on those same stations in 2017, and scores the held-out
fold's stations in 2014 and 2019. Held-out stations enter no loss, scale or
stopping decision. The bar is PyIRI as shipped (D7). A network on all 49
stations, otherwise identical, is trained beside it to measure what holding a
station out costs.

Evidence: decided by the user on 2026-11-22. Crossing folds with years keeps
test stations unseen in both place and time, so the network cannot learn a
station's own error in other years and read it back, which E005 to E009
could. Early stopping on training stations only is the setup a real use
would have: at a site with no ionosonde there is no local data to tune on.
The user chose it over stopping on the held-out stations in 2017, which
would let test stations choose the kept epoch.

Scope: the station-axis design for E010 and later transfer records. The
year split and the folds are v1's, unchanged. Storm readouts inside it use
D14's G1 windows.

## D16: splits v2 adds high-latitude stations to the station folds

Decision: `splits/v2.json`, written once by `scripts/make_splits_v2.py`,
copies v1's year split, storm split, headline stations and 5 folds
unchanged, and adds 10 stations to the folds: EI764 Eielson, KI167 Kiruna,
KS759 King Salmon, LO168 Lovozero, MM168 Murmansk, NO369 Norilsk, SMJ67
Sondrestrom, SO166 Sodankyla, THJ77 Thule and YA462 Yakutsk. A candidate
joins if it has 500 or more hours with a valid foF2 label in the year
split's train hours; all 10 do. In alphabetical order each goes to the fold
whose nearest member is farthest from it. Their labels live in
`data/labels_highlat/`, apart from `data/labels/`. LO168, MM168 and SO166
are placed from their own SAO file headers (`scripts/place_from_sao.py`),
which reproduce EI764's inventory position exactly; v2 stores every added
station's coordinates. v1 stays as it is for every earlier record.

Evidence: decided by the user on 2026-11-30, after E012 found held-out
high-latitude stations fall below the mid-latitude distance trend while the
seen network does not. In v1 the 3 high-latitude stations are 1,804 to
3,626 km from any training station. In v2 Gakona's nearest other-fold
station is Eielson at 273 km and Tromso's is Kiruna at 197 km. Jang Bogo's
stays HO54K at 3,626 km. The added stations have fewer than 9 years of
2010 to 2020, the v1 cut, so they enter by hours, not years.

Scope: the station axis only, for transfer records from E014 on. Rule
choices made with label counts and positions, never with model results.
The 72 h gap and the year split are v1's. MM168's header gives whole
degrees (69.0, 33.0), so its position is good to about 50 km. The fetch
dropped days under NOAA rate limits (`notes/data_sources.md`); the added
files were refetched until their day counts matched NOAA's listings, except
4 station-years whose listed days hold no file.

## D17: the final dataset and its locked test set

Decision: the final model uses a complete dataset for 2000 to 2024, with a
test set locked before any of it is fetched.

- Test: 2023 and 2024 at every admitted station, cycle 25's maximum and
  the May 2024 storm. Scored once per final model version and never used
  for any choice, including inputs, architecture, seeds or stopping.
- Validation: 2017, as in every record so far, and 2001, a cycle 23
  maximum year, so early stopping sees high solar activity. Training: the
  other years of 2000 to 2022. D10's 72 h gap applies around validation
  and test hours.
- Labels: refetched from scratch into `data/labels_full/` with the fixed
  fetch layer (a 429, 5xx or no reply is retried and never read as a
  missing day), and every station-year checked against the day
  directories NOAA lists.
- Stations: every station placed by the inventory or by its own SAO header
  (`data/sao_coords.json`, `data/sao_coords_unplaced.json`), admitted if
  it has at least 500 hours with a valid foF2 label in the training years,
  as D16. Stations within 20 km fold into one site (D10). Headers that
  name another station (SL051 names RL052, OS768 names SN437) are resolved
  before admission. The admitted set and its station folds go into a new
  splits file written after the fetch, from label counts and positions
  only.
- Drivers: OMNI2 extended to 2000 to 2024. If AE is missing for part of
  that range, a separate decision chooses between dropping those hours and
  E013's Kp and Dst fallback.
- Snapshot: a GitHub release attachment holding the labels, with the
  checksum and download command in the repository; uploaded only when the
  user says to.

Evidence: decided by the user on 2026-11-30. 2014 and 2019 are no longer a
clean test: every record read them and D12 was chosen after E007's test
numbers. The current labels miss about 17% of NOAA's days (trap 5) and
stop at 2020, so the network has never trained at solar maximum. The
mirror holds about 1,650 station-years at about 136 placed stations for
2000 to 2024, against 530 today. The user dropped the IRTAM comparison.

Scope: the final model and records built on the complete dataset. Records
E001 to E014 stay as run on data-v1 and v2. Storm readouts use D14's G1
events, recomputed from Kp over 2000 to 2024.

## D18: the final dataset is 2010 to 2024, validation 2014 and 2017

Decision: the final dataset covers 2010 to 2024, not 2000 to 2024, and the
second validation year is 2014 in place of 2001. Test stays 2023 and 2024.
The splits are `splits/v4.json`: the same 103 stations and five folds as
v3, training on 2010 to 2022 less 2014 and 2017, with D10's 72 h gap.
Everything else in D17 stands.

Evidence: decided by the user on 2026-12-01, after the full fetch. NOAA's
daily files, the labels' source, barely exist before 2010: 31 of the 532
station-years NOAA lists for 2000 to 2009 have them, one of them in 2001,
against 1,027 of about 1,120 for 2010 to 2024. The earlier years are held
only as one SAO file per sounding, about 3.8 million files at hourly
cadence, a week of throttled fetching with a new parser and data unit. E015's
first run on v3 scored no station in 2001. 2014 is cycle 24's maximum
(annual F10.7 about 146) with 80 stations, so early stopping still sees high
solar activity; it is no longer a test year. The cost is that training
loses its highest-activity year; 2012, 2013, 2015 and 2022 remain.

Scope: the final model and every record built on the final dataset from
E015 on. `splits/v3.json` stays committed as D17 wrote it and is not used.
Storm readouts use v4's 260 G1 events (train 181, validation 32, test 47).

## D19: screen station-years whose daytime foF2 is not physical

Decision: in the final dataset, a station-year is dropped, both foF2 and
hmF2, when more than 20% of its daytime foF2 hours (10 to 14 local time,
local time being UT plus longitude / 15 h) are below 2 MHz, among
station-years with at least 50 such hours. The rule reads labels only, is
applied by `scripts/final_data.py` to every year including the test years,
and was set before any network was trained on the final dataset.

Evidence: decided by the user on 2026-12-01, after E015. Over 2010 to
2022, 6 of 827 station-years have more than 5% of daytime foF2 below 2 MHz
and 4 more than 20%: AS237 2014 (61%) and 2015 (30%), KB548 2014 (28%) and
TK356 2014 (21%), all SAO-placed stations. AS237's rung 0 RMSE is 6.9 MHz
in 2014 against a validation median of 1.15. Daytime foF2 below 2 MHz is
not physical outside polar night, and no high-latitude station-year passes
5%. The E001 bounds (1 to 20 MHz) let these labels through, and under a
squared loss a few such years pull on training. The 20% cut drops the
four clear cases and keeps the two marginal ones (5.8% and 5.4%).

Scope: the final model and every record on the final dataset. E015 is
rerun with the screen, and its pins are the screened ones.

## D20: the final model

Decision: the final model is E005's network, variant D, with D12's
inputs: 61 causal drivers (1 day of history), an MLP 61 to 64 to 64 to
162 with GELU and a zero head, a correction to PyIRI's coefficients at
lmax 8 through the frozen basis, D6's loss, AdamW at 1e-3, batch 256, up
to 200 epochs with patience 20. It trains on `splits/v4.json`'s train
hours with D19's screen and stops early on the validation years 2014 and
2017.

- Seeds: 5, and the model is their mean correction. Averaging is steadier
  than picking a seed and does not spend validation on the pick.
- New sites: one network per v4 fold, trained without that fold's
  stations, 3 seeds averaged, as E010 (D15). A station's new-site score
  comes from the network that never saw it.
- Loss curves: train and validation loss by epoch only. The test years
  are read once, by the scorecard, after training is final. This is an
  exception to the standing request to log test loss, so that the locked
  test set (D17) is not looked at during development.
- No high-latitude fallback inside the model. The scorecard reports the
  polar cap and sites far from any training station separately (E014).
- The CNN and storm-stage experiment is not run first. If it is run later
  and wins, it makes a new model version, scored once on the same test set.

Evidence: decided by the user on 2026-12-01. E007 and E011 settle the
1-day window, E013 keeps Kp, Dst and AE, E010 and E014 the leave-station-
out readout, E015 the bars and pins on the final dataset.

Scope: the final model, version 1, recorded as E016, and its scorecard.

## D21: the research release ships E016's model with an hmF2 fallback

Decision: research release v1 ships E016's seen ensemble (5 seeds), the
networks E017 scored, unchanged. Where the trailing 81-day F10.7 exceeds
157 sfu, E016's training maximum, the release returns PyIRI's hmF2 instead
of the corrected one and flags those hours; foF2 is corrected everywhere.
Only the research release is in scope; the operational release stays a
plan in `notes/release_plan.md`. Retraining through 2024 and testing it on
fresh 2025 and 2026 data (E018) is a follow-up that, if it confirms the
hmF2 fix, makes a v1.1.

Evidence: decided by the user on 2026-12-01. E017 (exploratory) found
E016's hmF2 correction misbehaves above 157 sfu: in 2024 the model is worse
than PyIRI on hmF2 at the median station. The NOAA mirror stops in late
2024, and the only route found to 2025 and 2026 labels, GIRO's
`fastchar/getbest`, covers 39 of the 103 stations, throttles guest access,
returns "best" values (manual where they exist) that may differ from the
NOAA labels, and is licensed CC-BY-NC-SA. Verifying a retrained model would
take hours and decisions; the fallback is fully measured (it is PyIRI, whose
error E017 reports). The 157 sfu rule was set after seeing E017's test
results, and the model card says so.

Scope: research release v1. E016 and E017 stand as run. E018 is parked;
its draft record assumed NOAA data for 2025 and 2026, which does not exist,
and must be rewritten for GIRO before it runs.
