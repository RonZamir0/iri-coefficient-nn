# iri-coefficient-nn

A neural network that predicts a correction to PyIRI's spherical-harmonic
coefficients from space-weather drivers, and a measurement of how far that
correction transfers away from the stations it was trained on.

**Read [CLAUDE.md](CLAUDE.md) first if you are an agent**, and
[brain/objective.md](brain/objective.md) for what the project is and how success
is judged. This file is only the quickstart.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Or with conda (same packages, conda-forge plus PyIRI and PyVALION from pip):

```bash
conda env create -f environment.yml
conda activate iri-coefficient-nn
```

`curl` must be on the PATH. `sources.py` uses it rather than `requests` because
the data hosts are not trusted by Python's bundled certifi on at least one team
machine, and because it gives parallel downloads for free.

## Check the forward operator first

Everything rests on reproducing PyIRI's own contraction. This must pass before
anything else is meaningful:

```bash
PYTHONPATH=src python3 -m iricoeff.basis
```

Expected: max relative error ~1e-15 on all six parameters.

## Use the released model

Research release v1 corrects PyIRI's foF2 and hmF2 at any location and any
past hour from 2010 on, from archived space-weather indices. It is not a
live nowcast. What it was trained on, how it scored and where it is weak
are in [MODEL_CARD.md](MODEL_CARD.md); the weights and their manifest are
in `models/v1/`.

It needs an hourly OMNI2 driver table starting 120 days before the first
hour you predict. The command line and the example below read
`data/drivers_full.parquet` from the v4 snapshot (2000 to 2024). Or fetch
the years you need (seconds), starting the year before, and pass the file
with `--drivers`:

```bash
PYTHONPATH=src python3 -m iricoeff.fetch_drivers --years 2022-2024 --out data/drivers_2022_2024.parquet
```

From the shell, hourly at one or more locations (geographic degrees, east
longitude -180 to 180):

```bash
PYTHONPATH=src python3 -m iricoeff.model --time 2024-05-11T00 --end 2024-05-11T23 \
    --lat 40 50 --lon -105.3 14.6 [--csv out.csv]
```

From Python:

```python
import pandas as pd
from iricoeff import model

ens = model.load("models/v1")          # checks the weights against the manifest
drivers = model.read_drivers("data/drivers_full.parquet")
out = model.predict(ens, pd.date_range("2024-05-11", periods=24, freq="h"),
                    lat=[40.0, 50.0], lon=[-105.3, 14.6], drivers=drivers)
# columns: time, lat, lon, foF2_pyiri, foF2, hmF2_pyiri, hmF2, hmF2_corrected
```

`foF2` and `hmF2` are the corrected values; the `_pyiri` columns are PyIRI
0.1.7 as shipped. Where the trailing 81-day F10.7 exceeds 157 sfu, `hmF2`
is PyIRI's and `hmF2_corrected` is False, because the hmF2 correction does
not extrapolate past its training range (D21). Pass
`hmf2_max_f107_81=None`, or `--no-hmf2-fallback`, to turn that off. An
hour with a missing index gets NaN in the corrected columns.

The final dataset (103 stations, 2010 to 2024, `splits/v4.json`) is a
447 MB archive attached to the GitHub release `data-v4`, not stored in the
repository. From the repository root:

```bash
gh release download data-v4 --repo RonZamir0/iri-coefficient-nn
shasum -a 256 -c data-v4.tar.gz.sha256   # 173db8e1aff55105bc5baa25f4e612e33f1d067fa50226d6aaf93b46d5e9f113
tar -xzf data-v4.tar.gz                  # data/labels_full, drivers_full, positions_full
```

## Get the data

```bash
# station inventory, plus 20 maximally spread stations for the gate
PYTHONPATH=src python3 -m iricoeff.stations --out data/stations.json --spread 20

# labels: smoke-test a few days first, then the full pull (~1.5 h)
PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years 2015 --stations BC840 --days 70-80 --out data/labels
PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years 2010-2020 --out data/labels

# drivers: seconds. Fetch one extra year each side for the 81-day mean
PYTHONPATH=src python3 -m iricoeff.fetch_drivers --years 2009-2021 --out data/drivers.parquet

# benchmark: rate-limited to 15 s/request, so pick event windows
PYTHONPATH=src python3 -m iricoeff.fetch_irtam --start 2015-03-15 --end 2015-03-25 --cadence 60 --out data/irtam
```

Raw data in `data/` is gitignored; each experiment's outputs in `data/eNNN/`
are committed (`brain/brain_info.md`). Re-running the label fetcher skips
station-years already written, so it is safe to interrupt.

To skip the downloads on a new machine, restore the snapshot in `snapshot/`:
labels for the 49 usable stations 2010 to 2020, drivers, the station inventory,
the 2015 GAMBIT lists and the E001 to E004 outputs. It is one 210 MB archive
split into parts under GitHub's 100 MB file limit. From the repository root:

```bash
cat snapshot/data-v1.tar.gz.part-* | shasum -a 256   # cd54ecfb0aa564549d1c83185cbcbf82afc613885a33fde9d91ee8023e2a983f
cat snapshot/data-v1.tar.gz.part-* | tar -xzf -      # creates data/
```

`snapshot/data-v2.tar.gz` (13 MB) adds the 10 high-latitude stations of
`splits/v2.json` (D16): `data/labels_highlat/` and `data/sao_coords.json`.
Restore it after v1:

```bash
shasum -a 256 snapshot/data-v2.tar.gz   # 02c8b3d18e0d094666302b27f37515d65ffdbaa6576e44ac9f2452e0c0519d48
tar -xzf snapshot/data-v2.tar.gz        # adds to data/
```

data-v1's labels come from a fetch that dropped about 17% of listed days
under NOAA's rate limit; data-v2's were refetched until they matched NOAA's
listings. See trap 5 in `notes/data_sources.md`.

## Using the forward operator

```python
from iricoeff import basis

op = basis.build(
    year=2015, month=3,
    ut_hours=[0, 6, 12, 18],
    lat=[40.0, 54.6], lon=[-105.3, 13.4],
    params=("foF2", "hmF2"),
    lmax=8,                      # 81 SH modes, the head width per parameter
)

op.C0.shape        # (2 params, 2 solar anchors, 11 Fourier, 81 SH)
op.F_SH.shape      # (81, 4 times, 2 stations)  -- note the time axis
op.predict(f107=125.0).shape   # (2 params, 4 times, 2 stations)

# with a correction from a network:
op.predict(f107=125.0, C=op.C0 + dC)
```

In training, precompute shipped PyIRI at the stations with `basis.predict_day`,
keep `F_SH` as a non-trainable tensor, and let autograd carry the station error
back into `dC`:

```python
pred = pyiri + torch.einsum('tk,ktl->tl', net(drivers), F_SH)
```

## Three things that will bite you

1. **The basis is in magnetic local time, not UT**, so `F_SH` has a time axis
   and is not one fixed matrix per station.
2. **Missing values are `0.000`, not NaN**, in the daily label files. The
   fetchers mask them; anything you write yourself must too.
3. **Never split randomly.** 5-minute data is heavily autocorrelated. Split by
   station and by year. See brain/objective.md, Evaluation.

## Layout

```
CLAUDE.md                  orientation for agents: state, rules, gotchas
MODEL_CARD.md              the released model: use, data, scores, limits
models/v1/                 research release v1 weights and manifest.json
brain/brain_info.md        map of the brain, commands, experiment record template
brain/objective.md         the project, its experiments, how success is judged
brain/state.md             baseline, next action, open questions
brain/decisions.md         settled decisions with evidence and scope
brain/experiments/         experiment records
notes/method.md            reasoning behind the design, open questions
notes/data_sources.md      the three data routes, measured costs, data traps
notes/prior_art.md         positioning against Ji et al. and IRTAM
notes/pyiri_source_map.md  file and line references into PyIRI 0.1.7
src/iricoeff/basis.py      frozen forward operator (start here)
src/iricoeff/stations.py   inventory, spread selection, void measurement
src/iricoeff/fetch_*.py    the data sources (NOAA labels, OMNI2, IRTAM, GIRO)
src/iricoeff/model.py      the released model: load, predict, command line
scripts/                   experiment entry points, one per record
```

PyIRI is a pinned dependency at 0.1.7, pip-installed with its own coefficient
files, not vendored. The reference checkout is at `../PyIRI` on tag v0.1.7.

## Credits

Ionosonde data: the Global Ionospheric Radio Observatory (GIRO, Lowell
DIDBase), through the NOAA NCEI mirror, and each station's data provider.
Indices: NASA GSFC OMNIWeb (OMNI2). Background model: PyIRI 0.1.7
(Forsythe et al.).

The ionosonde data are licensed CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/) under the GIRO Rules of
the Road. The data snapshots in `snapshot/` and the `data-v4` release contain
that data filtered and converted to parquet; they are shared under the same
license. Please acknowledge each station's data provider.
