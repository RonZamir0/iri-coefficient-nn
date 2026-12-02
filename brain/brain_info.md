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
README.md                  setup, quickstart and the released model's use
MODEL_CARD.md              research release v1: use, data, scores, limits
models/v1/                 release v1 weights (E016's seen ensemble) and
                           manifest.json, committed (D21)
notes/release_plan.md      research release, E018 follow-up, operational plan
notes/method.md            reasoning behind the design
notes/data_sources.md      data routes, measured costs, data traps
notes/prior_art.md         positioning against Ji et al. and IRTAM
notes/pyiri_source_map.md  file and line references into PyIRI 0.1.7
notes/pipeline.png         diagram of the pipeline, drivers to corrected foF2
report/figures/            plain-language figures for the project report,
                           made by scripts/report_figures.py
notes/mlp.png              schematic of the network, layer sizes and weights
src/iricoeff/basis.py      frozen forward operator, the technical crux
src/iricoeff/stations.py   station inventory, spread selection, void measurement
src/iricoeff/sources.py    endpoints and the curl fetch layer
src/iricoeff/fetch_*.py    labels, drivers and the IRTAM benchmark
src/iricoeff/splits.py     applies splits/v1.json: hour labels, storms, sites
src/iricoeff/model.py      the released model: load, predict, command line
src/iricoeff/fetch_giro.py GIRO getbest labels for years past the NOAA mirror
splits/v1.json             frozen station, year and storm splits (D10), committed
splits/g1_v1.json          a second storm split, Kp G1 events as storms (D13)
splits/v2.json             v1 plus 10 high-latitude stations in the folds (D16)
splits/v3.json             final dataset 2000 to 2024 (D17), superseded by v4
splits/v4.json             final dataset 2010 to 2024, 103 stations, test
                           2023 and 2024, validation 2014 and 2017 (D18)
tests/                     operator, GAMBIT parser and split-rule tests
snapshot/                  data/ as of E004, a split archive; see README.md
scripts/                   experiment entry points, one per record, plus
                           fetch_labels.sh, make_splits.py,
                           training_plots.py, the shared loss-curve figure,
                           pipeline_diagram.py, which draws
                           notes/pipeline.png, and mlp_diagram.py,
                           which draws notes/mlp.png
brain/experiments/training/  train, validation and test loss by epoch for
                           every network trained from E008 on, and E005's
                           re-run
../PyIRI                   reference checkout on tag v0.1.7, never edited
```

`data/` holds labels for all 49 usable stations, 2010 to 2020 (479
station-years, 255 MB), drivers for 2009 to 2021, GAMBIT lists for 2015 and
the station inventory, all gitignored. `data/labels_highlat` holds the
10 high-latitude stations of v2 and `data/sao_coords.json` the positions
read from SAO headers; `snapshot/data-v2.tar.gz` restores both. It also holds each record's outputs
in `data/eNNN/`, which git tracks (see below). Commit 6ab5a33 added the E001
to E007 outputs without their models. Those 24 models, 2.2 MB, were added in
fc6c0ee on 2026-11-30.
`data/e005_rerun` is E005 repeated on 2026-11-18 with per-epoch train and
test loss; its results match `data/e005`, which stays as originally checked.
To get the raw data on a new machine, restore it from the archive in
`snapshot/` rather than re-downloading; the commands are in `README.md`. The
PyIRI that gets imported is the pip-installed copy, so its coefficient files
live in site-packages.

Git keeps every snapshot forever, so each new one adds its full size to every
clone. Make a new snapshot, `data-v2` and on, only when raw data that takes
hours to download changes: new years or stations, IRTAM beyond 2015, or a
re-fetch after a fetcher fix. Never put experiment outputs into a snapshot.

Experiment outputs are committed directly instead, as `data/eNNN/`: summary,
per-station table, run log, training curves and models. They are small, about
4 MB for E001 to E008, and they are the reference a re-run is compared with,
since a rebuild on another Python or torch can differ in the last digit.
`.gitignore` lets these folders in and keeps raw data out. Commit an output
folder with the record it belongs to. If a folder grows past a few MB, leave
its models out and say so in the record.

## Key commands

Run from the repository root.

```bash
PYTHONPATH=src python3 -m iricoeff.basis      # must agree with PyIRI to 1e-10
PYTHONPATH=src python3 -m pytest tests/ -q    # 23 tests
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
PYTHONPATH=src python3 scripts/e008_activity_classes.py  # E008, about 8 min; --smoke reads val only
PYTHONPATH=src python3 scripts/e008_figure.py       # E008 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e009_g1_storms.py    # E009, about 5 min; --smoke reads val only
PYTHONPATH=src python3 scripts/e009_figure.py       # E009 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e010_station_transfer.py  # E010, about 7 min; --smoke reads 2017 only
PYTHONPATH=src python3 scripts/e010_figure.py       # E010 figure and station map; map needs cartopy
PYTHONPATH=src python3 scripts/e011_storm_window.py  # E011, about 30 min; --smoke reads val only
PYTHONPATH=src python3 scripts/e011_figure.py       # E011 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e012_latitude_regime.py --out data/e012  # E012, seconds, reads data/e010
PYTHONPATH=src python3 scripts/e012_figure.py       # E012 figure into brain/experiments/
PYTHONPATH=src python3 scripts/e013_index_ablation.py --tag E013 --out data/e013  # E013, about 20 min; --smoke reads val only
PYTHONPATH=src python3 scripts/e013_figure.py       # E013 figure into brain/experiments/
PYTHONPATH=src python3 scripts/place_from_sao.py --labels data/labels_highlat --out data/sao_coords.json SO166:2014:200 MM168:2013:200 LO168:2015:200  # done; fills coordinates
PYTHONPATH=src python3 scripts/make_splits_v2.py    # rewrites splits/v2.json (D16); do not rerun
PYTHONPATH=src python3 scripts/e014_highlat_transfer.py --out data/e014  # E014, about 23 min; --smoke reads 2017 only
PYTHONPATH=src python3 scripts/e014_figure.py       # E014 figure into brain/experiments/
sh scripts/fetch_labels_full.sh <logdir>            # final labels into data/labels_full, about 8 h
PYTHONPATH=src python3 scripts/check_label_days.py --labels data/labels_full --out data/labels_full_days.csv --probe
PYTHONPATH=src python3 scripts/make_splits_v3.py --v4 --out splits/v4.json  # D18; do not rerun
PYTHONPATH=src python3 scripts/final_data.py        # builds the final-data cache in data/final, about 3 min
PYTHONPATH=src python3 scripts/e015_final_baselines.py --out data/e015  # E015, about 4 min
PYTHONPATH=src python3 scripts/e016_final_model.py --out data/e016  # E016, final model, about 40 min
PYTHONPATH=src python3 scripts/e017_scorecard.py --out data/e017   # E017, done 2026-12-01, do not rerun; --smoke scores validation
PYTHONPATH=src python3 scripts/e017_figure.py      # E017 figure into brain/experiments/
PYTHONPATH=src python3 scripts/package_release.py --out models/v1  # release v1 weights and manifest
PYTHONPATH=src python3 -m iricoeff.model --time 2024-05-11T00 --lat 40 --lon -105.3  # predict
PYTHONPATH=src python3 scripts/compare_giro_noaa.py  # E018 source check, GIRO against NOAA on 2024
PYTHONPATH=src python3 scripts/make_splits.py       # rewrites splits/v1.json; do not rerun
PYTHONPATH=src python3 scripts/make_splits_g1.py    # rewrites splits/g1_v1.json; do not rerun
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
