# Model card: iri-coefficient-nn v1.0

A neural network that corrects PyIRI 0.1.7's F2-peak model (foF2 and hmF2)
from space-weather indices. Research release v1 (decision D21 in
`brain/decisions.md`). Weights: `models/v1/`, with `manifest.json`.

## What it does

The network reads 61 space-weather inputs for an hour and outputs a
correction to PyIRI's spherical-harmonic coefficients for foF2 and hmF2
(lmax 8, 81 modes each). PyIRI's own frozen basis then turns the corrected
coefficients into values at any latitude and longitude. The network never
sees a location, so one model covers the globe, with or without an
ionosonde nearby.

- Architecture: a multilayer perceptron, 2 hidden layers of 64 with GELU,
  18,658 weights each. Five networks (seeds 0 to 4) are averaged.
- Output: PyIRI as shipped and the corrected value, per UT hour and
  location. foF2 in MHz, hmF2 in km.
- Code: `src/iricoeff/model.py` (`load`, `predict`, and a command line).

## Intended use

Research on archived indices: recomputing the corrected F2 peak for any
past hour from 2010 on, reproducing this project's scores, and studying
past storms.

It is not a live nowcast. It was scored only on definitive OMNI2 indices,
not on the real-time ones a nowcast would use (real-time AE and Dst are
provisional and revised later). An operational release is planned but not
built (`notes/release_plan.md`).

## Inputs

Hourly OMNI2 indices, from `iricoeff.fetch_drivers`. For each hour:

| Input | Count | Notes |
|---|---|---|
| F10.7, daily | 2 | today and yesterday; a day's value is used from 21 UT on |
| F10.7, trailing 81-day mean | 1 | at least 60 days present |
| Kp | 8 | the last 8 completed 3-hour blocks |
| Dst | 24 | the previous 24 hours, nT |
| log(1 + AE) | 24 | the previous 24 hours, AE in nT |
| day of year | 2 | sine and cosine |

Every input is known by the hour it serves. F10.7 is OMNI2's, adjusted to
1 AU. The driver table must start at least 120 days before the first
predicted hour. An hour with any input missing gets no correction (NaN in
the corrected columns, PyIRI's values kept).

## Training data

- Labels: hourly foF2 and hmF2 at 103 ionosondes, 2010 to 2022, from the
  GIRO archive as mirrored by NOAA NCEI. Hourly value: the median of
  the records within 7.5 minutes of the hour, foF2 1 to 20 MHz,
  hmF2 150 to 600 km. Station-years that autoscale nonsense (more than 20%
  of daytime foF2 below 2 MHz) are removed (D19).
- Split by year, never at random: train 2010 to 2022 less 2014 and 2017,
  validation 2014 and 2017, test 2023 and 2024 (`splits/v4.json`, D18).
- Data snapshot: `data-v4.tar.gz`, sha256 in the manifest.

## Evaluation

Scored once on the locked test years 2023 and 2024, which were never used
for a choice (record E017). Per station: RMSE over the test hours, then the
median over stations. "Error removed" is the share of PyIRI's mean squared
error the model removes. "Not seen" scores each station with a network
trained without it (E016's fold networks, not shipped), so it measures a
site with no training data.

| foF2 | Stations | PyIRI (MHz) | Model (MHz) | Error removed | Beats PyIRI at |
|---|---|---|---|---|---|
| All test hours | 48 | 1.430 | 1.088 | 0.30 | 48 |
| Station not seen | 48 | 1.430 | 1.108 | 0.27 | 45 |
| G1 or larger storms | 48 | 1.637 | 1.256 | 0.37 | 48 |
| May 2024 storm | 19 | 3.271 | 2.143 | 0.61 | 19 |
| Daily F10.7 200 or more | 46 | 1.817 | 1.200 | 0.53 | 45 |

The best station-offset baseline (each station's mean error removed) has a
median of 1.324 MHz; the model beats it at 47 of 48 stations.

| hmF2 | Stations | PyIRI (km) | Model (km) | Error removed | Beats PyIRI at |
|---|---|---|---|---|---|
| All test hours | 46 | 32.1 | 29.6 | 0.16 | 41 |
| Station not seen | 46 | 32.1 | 30.7 | 0.13 | 36 |
| 2024 only | 39 | 31.5 | 32.1 | 0.08 | 22 |

The hmF2 rows are the networks without the fallback below.

Bias is observed minus predicted. PyIRI overestimates foF2 at this solar
maximum (median bias -0.43 MHz); the model's is +0.02 MHz.

## The hmF2 fallback

Where the trailing 81-day F10.7 exceeds 157 sfu, the release returns
PyIRI's hmF2 unchanged and sets `hmF2_corrected` to False. foF2 is
corrected at every flux level.

Why: training reached a trailing F10.7 of 157.3 sfu. Beyond it the hmF2
correction extrapolates badly. In 2024 PyIRI's hmF2 is 3.9 km too high at
the median station and the model lowers it too far, to 3.3 km too low, so
the model loses to PyIRI on hmF2 in 2024. This rule was set after seeing
the test results, so it is not an independent test; with it, hmF2 above
157 sfu has exactly PyIRI's error. In 2023 and 2024 it applies to 12,147
of 17,544 hours. Pass `hmf2_max_f107_81=None` (or `--no-hmf2-fallback`) to
turn it off.

## Limits

- Polar cap (quasi-dipole latitude 75 degrees or more): 2 test stations.
  A network that never saw the station is worse than PyIRI there (foF2
  error removed -0.17). Treat polar-cap output as PyIRI's.
- Far from any training station: sites over 1,500 km from the nearest one
  keep 0.12 of PyIRI's foF2 error removed, against 0.41 within 500 km.
- Low latitudes rest on 4 test stations (foF2 0.24 removed), high
  latitudes (60 to 75 degrees) on 7 (0.14).
- hmF2 gains are smaller and transfer less well than foF2's.
- Flux beyond training: training saw daily F10.7 up to 257 sfu and a
  trailing mean up to 157 sfu. 21 test days exceeded 257 (up to 413);
  they are inside the F10.7 200 or more row above.
- Indices: scores use definitive OMNI2 values. Real-time indices will
  cost some skill, by an amount not yet measured.

## Reproduce

```bash
PYTHONPATH=src python3 -m iricoeff.basis            # forward operator check
PYTHONPATH=src python3 -m pytest tests/ -q          # includes the release tests
PYTHONPATH=src python3 -m iricoeff.model --time 2024-05-11T00 --end 2024-05-11T23 --lat 40 --lon -105.3
```

E016 trained the weights (`scripts/e016_final_model.py`, about 40 min) and
E017 scored them (`scripts/e017_scorecard.py`); their records are in
`brain/experiments/`.

## Credits

Ionosonde data: the Global Ionospheric Radio Observatory (GIRO, Lowell
DIDBase), through the NOAA NCEI mirror, and each station's data provider.
GIRO asks that the provider of each station be acknowledged. Indices: NASA
GSFC OMNIWeb (OMNI2). Background model: PyIRI 0.1.7.
