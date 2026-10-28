# iri-coefficient-nn

A neural network that predicts a correction to PyIRI's spherical-harmonic
coefficients from space-weather drivers, and a measurement of how far that
correction transfers away from the stations it was trained on.

**Read [OBJECTIVE.md](OBJECTIVE.md) first.** It holds the objective, the
experiments, the evaluation protocol, the measured data costs, and the traps.
This file is only the quickstart.

## Setup

```bash
python3 -m pip install -r requirements.txt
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
# station inventory, plus 20 maximally spread stations for week 1
PYTHONPATH=src python3 -m iricoeff.stations --out data/stations.json --spread 20

# labels: smoke-test a few days first, then the full pull (~1.5 h)
PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years 2015 --stations BC840 --days 70-80 --out data/labels
PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years 2010-2020 --out data/labels

# drivers: seconds. Fetch one extra year each side for the 81-day mean
PYTHONPATH=src python3 -m iricoeff.fetch_drivers --years 2009-2021 --out data/drivers.parquet

# benchmark: rate-limited to 15 s/request, so pick event windows
PYTHONPATH=src python3 -m iricoeff.fetch_irtam --start 2015-03-15 --end 2015-03-25 --cadence 60 --out data/irtam
```

`data/` is gitignored. Re-running the label fetcher skips station-years already
written, so it is safe to interrupt.

## Using the forward operator

```python
from iricoeff import basis

op = basis.build(
    year=2015, month=3,
    ut_hours=[0, 6, 12, 18],
    lat=[40.0, 54.6], lon=[-105.3, 13.4],
    params=("foF2", "hmF2"),
    lmax=8,                      # 81 SH modes -> an 891-wide output head
)

op.C0.shape        # (2 params, 2 solar anchors, 11 Fourier, 81 SH)
op.F_SH.shape      # (81, 4 times, 2 stations)  -- note the time axis
op.predict(f107=125.0).shape   # (2 params, 4 times, 2 stations)

# with a correction from a network:
op.predict(f107=125.0, C=op.C0 + dC)
```

In training, keep `F_FS` and `F_SH` as non-trainable tensors and let autograd
carry the station error back into `dC`:

```python
pred = torch.einsum('ij,jk,kil->il', F_FS, C0 + net(drivers), F_SH)
```

## Three things that will bite you

1. **The basis is in magnetic local time, not UT**, so `F_SH` has a time axis
   and is not one fixed matrix per station.
2. **Missing values are `0.000`, not NaN**, in the daily label files. The
   fetchers mask them; anything you write yourself must too.
3. **Never split randomly.** 5-minute data is heavily autocorrelated. Split by
   station and by year. See OBJECTIVE.md, Evaluation.

## Layout

```
OBJECTIVE.md               objective, experiments, protocol, data, status
notes/pyiri_source_map.md  file:line pointers into PyIRI 0.1.7
src/iricoeff/basis.py      frozen forward operator (start here)
src/iricoeff/stations.py   inventory, spread selection, void measurement
src/iricoeff/fetch_*.py    the three data sources
```

PyIRI is a pinned dependency, not vendored. See OBJECTIVE.md.
