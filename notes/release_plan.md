# Release plan

Three pieces, in order. Research release v1 ships the scored final model
with the code to reproduce and use it on archived indices (D21). A
follow-up, E018, may produce v1.1 with retrained weights if fresh data
confirms an hmF2 fix. The operational release, running the model as a
nowcast on live indices, is a plan only; the user chose the research
release alone on 2026-12-01.

Status lives in `brain/state.md`; this file holds the plan.

## Research release v1 (D21)

A research release lets anyone recompute the corrected ionosphere for any
past hour from archived space-weather indices, reproduce the project's
numbers, and study past storms. It does not run on live data.

Done:

- Prediction function `src/iricoeff/model.py`: `load(folder)`,
  `features(drivers, hours)`, `predict(ens, times, lat, lon, drivers,
  hmf2_max_f107_81=None)`, at any location through the frozen basis.
  `tests/test_model.py` checks it reproduces the training scripts' inputs
  exactly, PyIRI to 1e-10 and the corrections to float precision, and the
  fallback. Committed in 9ac2ed2.
- Data snapshot `data/release/data-v4.tar.gz` (447 MB; labels_full,
  drivers_full, positions_full, splits/v4.json) and its sha256,
  173db8e1aff55105bc5baa25f4e612e33f1d067fa50226d6aaf93b46d5e9f113.
  Local only; `data/` is gitignored. Upload instructions are below.

To do, in order:

1. Package the weights: a script (`scripts/package_release.py`) that copies
   `data/e016/model_seen_seed{0..4}.pt` into `models/v1/` with
   `manifest.json`: model version, the 61 inputs and their order, input
   standardization, D6 scale, seeds, `splits/v4.json`, the data snapshot's
   sha256, the code commit, the hmF2 fallback (`hmf2_max_f107_81: 157.0`),
   and E017's headline scores. About 1 MB; committed.
2. Make the fallback the release default: `model.load` reads the manifest
   when present and `predict` uses its `hmf2_max_f107_81` unless the
   caller overrides it. Add a test that `models/v1` reproduces E017's
   corrections at a few hours.
3. Command-line entry point: `python -m iricoeff.model --time
   2024-05-11T00 --lat 40 --lon -105.3 [--drivers ...] [--weights
   models/v1]` printing PyIRI's and the corrected foF2 and hmF2.
4. Model card, `MODEL_CARD.md`:
   - Intended use: research on archived indices; not a live nowcast.
   - Inputs (D12's 61 drivers from OMNI2) and outputs, units, and the
     sign convention: bias is observed minus predicted.
   - Training data: 103 stations, 2010 to 2022 less 2014 and 2017,
     validation 2014 and 2017, D19's screen (D17, D18).
   - Scores from E017 on 2023 and 2024, never used for a choice: foF2
     median RMSE 1.088 MHz against PyIRI 1.430 and the best offset 1.324,
     0.30 of PyIRI's MSE removed (0.27 at stations never seen), storms
     0.37, the May 2024 storm 0.61, F10.7 of 200 or more 0.53; hmF2 0.16
     overall.
   - Limits: the polar cap (2 test stations, the never-seen network worse
     than PyIRI); sites over 1,500 km from any training station (0.12);
     low latitudes (4 stations); scores use definitive OMNI2 indices, not
     live ones; the hmF2 fallback above 157 sfu and that it was set after
     seeing the test results.
   - Credits: GIRO and NOAA NCEI for ionosonde data, NASA OMNIWeb for
     drivers, PyIRI 0.1.7.
5. README: install, restore the snapshot, a `predict` example, the CLI.
6. Bookkeeping: `brain/state.md`, `brain/brain_info.md`, `CLAUDE.md`.
7. The user uploads the snapshot (below). A local git tag `v1.0`; pushed
   only when the user says so.

Snapshot upload, by the user, from the repository root:

```bash
gh auth status
shasum -a 256 -c data/release/data-v4.tar.gz.sha256
gh release create data-v4 data/release/data-v4.tar.gz data/release/data-v4.tar.gz.sha256 \
  --repo RonZamir0/iri-coefficient-nn --target main \
  --title "Data snapshot v4 (final dataset, D17-D19)" \
  --notes "Restore from the repository root: tar -xzf data-v4.tar.gz. sha256 173db8e1aff55105bc5baa25f4e612e33f1d067fa50226d6aaf93b46d5e9f113."
gh release view data-v4 --repo RonZamir0/iri-coefficient-nn
```

`--target main` tags GitHub's main, which lacks unpushed local commits;
push first if the tag should point at the release code. A public
repository makes the data public.

## Follow-up: E018 and a possible v1.1 (parked)

Question: does training through 2024 fix hmF2 above 157 sfu? E017
(exploratory) found E016's hmF2 correction jumps beyond its training range
(trailing 81-day F10.7 at most 157 sfu): -0.7 km at 150 to 180, -7.8 at
180 to 210, -3.2 at 210 to 240, overshooting PyIRI's 3.9 km excess.
Retraining through 2024 extends the range to 231 sfu. 2025 has 149 days
above 157 sfu (maximum 197), so it is the test.

State of the drafts, all uncommitted:

- `brain/experiments/E018_release_model.md` and
  `scripts/e018_release_model.py`: written for NOAA labels in 2025 and
  2026, which do not exist. The hypothesis, guards and ship rule carry
  over; the data section must be rewritten for GIRO and for the station
  set that has 2025 data, before anything runs.
- `scripts/make_splits_v3.py` has a `--version 5` (years 2010 to 2026,
  test 2025 and 2026, v4's stations and folds); `splits/v5.json` was never
  written.
- `data/drivers_v5.parquet`: OMNI2 1999 to 2026, identical to
  `drivers_full` over 1999 to 2024; complete through October 2026,
  November partial (AE 27%), December empty.
- `src/iricoeff/fetch_giro.py`: a `getbest` fetcher writing label files in
  `fetch_ionosonde`'s layout (plus a `cs` column). Written, never run.

Data route (probe of 2026-12-01; details in `notes/data_sources.md`):
GIRO's `https://lgdc.uml.edu/fastchar/getbest`, which the DIDBase web form
redirects to. 39 of the 103 stations have 2025 or 2026 data, 30 both.
Guest access returned database errors after about 90 queries; a free
account is available from GIRO (Ivan_Galkin@uml.edu).

Steps:

1. Compare sources first: fetch a few 2024 days at about 5 stations with
   both NOAA labels and GIRO data (e.g. JR055, EB040, AT138, PQ052,
   EG931), and compare hour by hour with `data/labels_full`. If they
   differ, decide (a decision record) between keeping only autoscaled
   values (CS not 999), keeping only stations that agree, or accepting the
   mix as a stated deviation.
2. Fetch 2025 and January to October 2026 for the 39 stations with
   `fetch_giro` into a separate folder (e.g. `data/labels_giro`), about 850
   monthly requests at 10 s spacing: 2.5 hours or more on guest access.
3. Count stations with hmF2 on 2025's high-flux days; that bounds the
   primary test's power.
4. Rewrite E018's record and script for the GIRO folder and its stations,
   write `splits/v5.json`, then run: retrain (about 45 min), score E016's
   model and the retrained one, paired by station.
5. If the rule ships v2, package it as `models/v1.1` with E018's scores;
   otherwise v1 stands and the fallback stays.

GIRO's data are CC-BY-NC-SA 4.0 with acknowledgement of each station's
provider: fine for research, restrictive for commercial use.

## Operational release (plan only)

An operational release produces the corrected ionosphere for the current
hour from live indices, as D11 designed the model to. It needs everything
above plus a live input path, and a measured cost of live inputs.

1. Live driver fetcher, building the same hourly table as OMNI2. Sources
   checked on 2026-12-01, all answering:

   | Input | Source | Notes |
   |---|---|---|
   | F10.7 | Space Weather Canada `fluxtable.txt` (Penticton) | daily since 2004, observed and 1-AU adjusted columns, three readings a day |
   | Kp | GFZ `https://kp.gfz.de/app/files/Kp_ap_nowcast.txt` | 3-hourly nowcast; the old `kp.gfz-potsdam.de` host redirects |
   | Dst | Kyoto quicklook, or SWPC `products/kyoto-dst.json` | hourly; the JSON holds about 7 days |
   | AE | Kyoto real-time AE, `ae_realtime/` | daily pages; archive back to 2021 |

   History needed per hour: about 81 days of F10.7 (60 at least, as the
   trailing mean uses), 24 hours of Dst and AE, and 8 Kp blocks.
2. Match the training definitions exactly: OMNI2's F10.7 is adjusted to 1
   AU (open question 8), so use the adjusted column; the day's F10.7 is
   used from 21 UT, as in training; Kp in tenths divided by 10.
3. Missing or stale inputs: fall back to PyIRI as shipped and flag the
   output, never predict from filled values.
4. Consistency check: build the live table for a month that OMNI2 also
   covers and report the difference per index.
5. Measure the cost of live inputs (open question 9). Rebuild the inputs
   from the real-time archives (GFZ nowcast Kp from 2019, Kyoto real-time
   AE from 2021, quicklook Dst) for 2023 to 2026 and score the shipped
   model on them against the same hours with OMNI2 inputs. This measures
   input degradation, not a model choice, so it may read the test years.
   Real-time AE uses fewer magnetometers and often reads low; expect it to
   cost the most.
6. Running it: a command-line nowcast for a list of locations, with
   logging of the inputs used and their age. Live validation against GIRO
   (`getbest`, above) would also accumulate a fresh test set over time.
   A service, scheduling and monitoring are out of scope until asked for.

Risks: real-time AE and Dst are revised later, feeds have outages, the
observed and adjusted F10.7 differ by a few percent through the year, and
GIRO's non-commercial license limits commercial use of live validation.
