# Release plan

Two releases, in order. The research release ships the final model with
the code to reproduce and use it on archived indices. The operational
release runs the same model as a nowcast on live indices. Agreed with the
user on 2026-12-01: research release first, operational release planned
here and started after it.

Status lives in `brain/state.md`; this file holds the plan.

## Research release

A research release lets anyone recompute the corrected ionosphere for any
past hour from archived space-weather indices, reproduce the project's
numbers, and study past storms. It does not run on live data.

1. Choose the shipped weights (E018, D21).
   - Retrain D20's recipe on 2010 to 2024 (2014 and 2017 still the
     validation years), so the model sees the 2023 and 2024 solar maximum.
   - Fetch 2025 and January to October 2026 labels and drivers, which no
     record has read, and score the retrained model and E016's model on
     them, paired by station.
   - Ship the retrained model if it beats E016's on hmF2 on 2025's
     high-flux days without losing foF2 or quiet-time 2026; otherwise ship
     E016's and tell users to keep PyIRI's hmF2 above the old flux range.
     The exact rule is in E018's record, fixed before it runs.
2. Prediction function in the package, `src/iricoeff/model.py`.
   - `load(folder)` reads the ensemble's weights, input statistics, D6
     scale and manifest.
   - `predict(times, lat, lon, drivers)` returns PyIRI's and the corrected
     foF2 and hmF2 at any location, including ones with no ionosonde,
     through the frozen basis. Inputs are built by the same code as
     training, moved from `scripts/e005_first_network.py` and
     `scripts/e007_driver_window.py` into the package.
   - Tests: the function reproduces the training scripts' corrections to
     1e-6, and E018's median RMSE at a few stations.
3. Weights committed under `models/<version>/` with a manifest: inputs and
   their order, standardization, D6 scale, seeds, splits file, data and
   code commit, and the scores that describe it.
4. Model card, `MODEL_CARD.md`: intended use, inputs and outputs, units
   and the sign convention (bias is observed minus predicted), training
   data, scores (E017 for the scored model, E018 for the shipped one), and
   limits: the polar cap, sites over 1,500 km from any training station,
   low latitudes (few stations), hmF2 at solar flux beyond training, and
   that scores used definitive OMNI2 indices, not live ones.
5. README quickstart: install, restore the data, run a prediction.
6. Data snapshot: `data/labels_full`, the driver file and the splits as one
   archive with a sha256 and restore commands in the README, prepared for
   a GitHub release attachment. Uploaded only when the user says so.
7. A git tag for the release, local; pushed only when the user says so.

## Operational release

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
   logging of the inputs used and their age. A service, scheduling and
   monitoring against incoming GIRO data are out of scope until asked for.

Risks: real-time AE and Dst are revised later, feeds have outages, and
the observed and adjusted F10.7 differ by a few percent through the year.
