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
src/iricoeff/fetch_*.py    the three data sources
scripts/                   experiment entry points, one per record
```

PyIRI is a pinned dependency at 0.1.7, pip-installed with its own coefficient
files, not vendored. The reference checkout is at `../PyIRI` on tag v0.1.7.
