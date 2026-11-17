# Brain

The project's working memory. Keep every file short and factual, in plain
sentences, without bold or em dashes.

## Files

| File | Holds | Read it |
|---|---|---|
| `brain_info.md` | this map, the commands, the record template | first, every session |
| `state.md` | baseline, next action, open questions, known errors | every session, and update it before ending one |
| `objective.md` | the project, its experiments, how success is judged | on a cold start, and before changing an experiment |
| `decisions.md` | settled decisions with evidence and scope | before reopening a choice, and add to it when one is settled |
| `experiments/` | one record per experiment | before repeating or building on a run |

`objective.md` carries no status. Status goes in `state.md`.

## Repository map

```
brain/                     this directory
CLAUDE.md                  rules and gotchas for agents
README.md                  setup and quickstart
notes/method.md            reasoning behind the design
notes/data_sources.md      data routes, measured costs, data traps
notes/prior_art.md         positioning against Ji et al. and IRTAM
notes/pyiri_source_map.md  file and line references into PyIRI 0.1.7
src/iricoeff/basis.py      frozen forward operator, the technical crux
src/iricoeff/stations.py   station inventory, spread selection, void measurement
src/iricoeff/sources.py    endpoints and the curl fetch layer
src/iricoeff/fetch_*.py    labels, drivers and the IRTAM benchmark
src/iricoeff/splits.py     applies splits/v1.json: hour labels, storms, sites
splits/v1.json             frozen station, year and storm splits (D10), committed
tests/                     operator, GAMBIT parser and split-rule tests
snapshot/                  data/ as of E004, a split archive; see README.md
scripts/                   experiment entry points, one per record, plus
                           fetch_labels.sh and make_splits.py
../PyIRI                   reference checkout on tag v0.1.7, never edited
```

`data/` is gitignored and holds labels for all 49 usable stations, 2010 to
2020 (479 station-years, 255 MB), drivers for 2009 to 2021, GAMBIT lists for
2015, the station inventory and the E001 to E007 outputs, including the
trained models of E005 to E007. On a new machine, restore it from the
archive in `snapshot/` rather than re-downloading; the commands are in
`README.md`. The PyIRI that gets imported is the pip-installed copy, so its
coefficient files live in site-packages.

Git keeps every snapshot forever, so each new one adds its full size to every
clone. Make a new snapshot, `data-v2` and on, only when raw data that takes
hours to download changes: new years or stations, IRTAM beyond 2015, or a
re-fetch after a fetcher fix. Never snapshot experiment outputs; their scripts
rebuild them in minutes.

## Key commands

Run from the repository root.

```bash
PYTHONPATH=src python3 -m iricoeff.basis      # must agree with PyIRI to 1e-10
PYTHONPATH=src python3 -m pytest tests/ -q    # 14 tests
PYTHONPATH=src python3 scripts/e001_gate.py   # E001, needs labels and drivers
PYTHONPATH=src python3 scripts/e002_short_range.py  # E002, also needs data/stations.json
PYTHONPATH=src python3 scripts/e002_figure.py       # E002 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e003_irtam_free.py   # E003, needs data/irtam_2015
PYTHONPATH=src python3 scripts/e004_baselines.py    # E004, about 2 min, all labels
PYTHONPATH=src python3 scripts/e005_first_network.py  # E005, about 4 min; --smoke checks only
PYTHONPATH=src python3 scripts/e005_figure.py       # E005 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e006_season_drivers.py  # E006, about 6 min; --smoke reads val only
PYTHONPATH=src python3 scripts/e006_figure.py       # E006 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e007_driver_window.py  # E007, about 7 min; --smoke reads val only
PYTHONPATH=src python3 scripts/e007_figure.py       # E007 figure into brain/experiments/
PYTHONPATH=src python3 scripts/make_splits.py       # rewrites splits/v1.json; do not rerun
sh scripts/fetch_labels.sh 2010-2020                # all labels, hours; skips finished files
PYTHONPATH=src python3 -m iricoeff.stations --out data/stations.json --spread 20
PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years 2015 --stations BC840 --days 70-80 --out data/labels
PYTHONPATH=src python3 -m iricoeff.fetch_drivers --years 2009-2021 --out data/drivers.parquet
PYTHONPATH=src python3 -m iricoeff.fetch_irtam --start 2015-03-15 --end 2015-03-25 --cadence 60 --out data/irtam
```

## Experiment records

Records are numbered in run order: E001, E002 and so on. These numbers are not
the E1 to E4 of `objective.md`. A record says which objective experiment it
serves. Save each one as `experiments/E001_short_name.md`.

```markdown
# E001: short name

Serves: the gate, or E1 to E4 from objective.md.

Hypothesis: what should happen, and the result that would refute it.

Date and model: YYYY-MM-DD. The agent model that ran it, and the network variant
if one was trained.

Starting commit: the hash the run started from.

Change: what differs from that commit, including data and settings.

Dev check lines: the exact output lines the decision rests on, pasted rather
than summarized. Include the line from iricoeff.basis.

Decision: what this result changes, and the next action.

Not verified: what was assumed, skipped, or could not be checked.
```
