# Context for Claude sessions

Neural network that corrects PyIRI's spherical-harmonic coefficients from
space-weather drivers, to measure how far the correction transfers away from
the stations it was trained on.

## Read in this order

The `resume-work` skill in `.claude/skills/` covers orientation, checks and
working standards; use it at the start of a session.

1. `brain/brain_info.md`. Map of the brain, key commands, the record template.
2. `brain/state.md`. Baseline, next action and open questions.
3. `brain/objective.md`. What the project is, the experiments, how success is
   judged.
4. `notes/method.md`. The reasoning behind the design, and the open questions.
5. `src/iricoeff/basis.py`. The technical crux; its docstring explains the rest.

Also in notes/: `data_sources.md` (routes, measured costs, data traps),
`pyiri_source_map.md` (file and line references into PyIRI), `prior_art.md`
(positioning against Ji et al. and IRTAM).

## What exists

Working and verified: the frozen forward operator (`basis.py`), the three data
fetchers, the station inventory, and the frozen splits in `splits/v1.json`
(read them through `iricoeff.splits`). Tests pass.

The gate (E001 and E002) has run on 2015 labels and passed. E003 triggered
the D8 fallback, so the main station result is leave-station-out. E004
measured baselines 0 to 3 on the frozen splits; they are the bars a network
must beat. E005 trained the first network on the year split and it beats
rung 2 at 47 or 48 of 49 stations on foF2, so its hypothesis holds. All its
test stations also trained, so this is not yet transfer; E010 measures that.
E006 found most of that gain is driver skill, with a smaller seasonal term.
E007 found a day of driver history helps and more adds little, so D12 sets
a 1-day window, 61 inputs, for networks from E008 on. E008 found the network
removes the same share of PyIRI's foF2 error in G1 storms as in quiet time,
and, trained on the storm split, beats PyIRI in major Dst storms at 45 of 47
stations, with the geomagnetic indices carrying that storm skill. E009
trained a network on a second storm split with Kp G1 events as the storms
(`splits/g1_v1.json`, D13); it beats PyIRI on held-out G1 storms at all 49
stations. D14 then made a G1 event or larger the project's definition of a
storm from E010 on. E010 (D15) trained one network per station fold and
scored each station from the network that never saw it: it beats PyIRI on
foF2 at 43 or 44 of 49 stations and keeps 0.86 of the seen network's gain,
falling with distance; hmF2 transfers poorly. E012 (exploratory) found
that within mid latitudes the held-out gain falls with distance, and that
the 3 high-latitude stations fall below that trend when held out but not
when seen, so the 2,000 km reach is a mid-latitude result. E013 found
the storm skill mostly shared between Kp, Dst and AE: any one alone keeps
most of it, but each is needed, so D12's inputs stand. D16 added 10
high-latitude stations (`splits/v2.json`); E014 found that with a
high-latitude neighbour within 300 km, held-out Gakona and Tromso now beat
PyIRI, so the high-latitude loss is mostly coverage. `data/labels` misses
about 17% of NOAA's days to a rate-limited fetch (`notes/data_sources.md`,
trap 5). E011 swept the driver window
on the G1 storm split: 3 days does not reliably beat 1 day during storms,
even in recovery, so D12's window stands. Every trained network writes
loss curves to `brain/experiments/training/`.

The final model's data (D17, D18): `data/labels_full` (refetched with a
fixed fetcher, 98.5% of NOAA's listed days) and `splits/v4.json`, 103
stations, 2010 to 2024, test 2023 and 2024 locked, validation 2014 and
2017. Read it through `scripts/final_data.py`, which applies D19's label
screen and blanks test-year labels unless asked not to. Daily files barely
exist before 2010, so 2000 to 2009 is out. E015 re-baselined on it, on validation years only:
rung 2 beats rung 0 at 64 of 84 stations, and its medians are the pins
the final model's script must reproduce. E016 trained the final model (D20: the E005
network, D12 inputs, 5 seeds averaged, plus one network per fold), and
E017 scored it once on the locked test years: it beats rung 2 at 47 of
48 stations on foF2, removing 0.30 of PyIRI's error (0.27 at stations it
never saw, 0.61 in the May 2024 storm). hmF2 in 2024 and the polar cap
are its weak spots. Do not rerun E017 for this model version. The research release
(D21) ships E016's model with a fallback to PyIRI's hmF2 above a trailing
81-day F10.7 of 157 sfu. Its weights and manifest are in `models/v1/`,
`MODEL_CARD.md` describes it, and `src/iricoeff/model.py` predicts at any
location (also `python -m iricoeff.model`). `notes/release_plan.md` holds
the release steps, the E018 follow-up and the operational plan.
`brain/state.md` has the current state and next action.

Progress lives in `brain/state.md`, decisions in `brain/decisions.md` and
experiment records in `brain/experiments/`. Do not record status in
`brain/objective.md`.

## Commands

```bash
PYTHONPATH=src python3 -m iricoeff.basis          # verify operator, do this first
PYTHONPATH=src python3 -m pytest tests/ -q        # 23 tests
PYTHONPATH=src python3 -m iricoeff.stations --out data/stations.json --spread 20
PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years 2015 --stations BC840 --days 70-80 --out data/labels
PYTHONPATH=src python3 -m iricoeff.fetch_drivers --years 2009-2021 --out data/drivers.parquet
```

Full command set and costs are in `README.md`. The full label pull is about
1.5 hours; smoke-test with `--days` first.

## Rules that must hold

- The network receives drivers only, never latitude or longitude. Location
  enters after the network, through the frozen basis.
- `python -m iricoeff.basis` must agree with PyIRI to better than 1e-10. It is
  2.5e-15 today. If this fails, stop; nothing downstream is trustworthy.
- PyIRI is a pinned dependency at 0.1.7, pip-installed with its own coefficient
  files. Do not vendor, fork or edit it. The reference checkout is at
  `../PyIRI` on tag v0.1.7.
- One model covers all stations. No per-station models.
- Network inputs must be available in near real time, so the model is a
  nowcast (D11). Use a trailing 81-day F10.7 mean, never the centered
  `f107_81` column.
- Never split data randomly. Split by station, year and storm. Five-minute data
  is autocorrelated and a random split invents skill.
- Fitting the coefficient correction at a fixed time is convex least squares,
  so it is a diagnostic, never the method.

## Gotchas that waste sessions

- The spherical-harmonic basis is in quasi-dipole latitude and magnetic local
  time, not latitude, longitude and UT. So `F_SH` carries a time axis and there
  is no single fixed matrix per station.
- Missing values in the label files are `0.000`, not NaN (`9999.000` in SAO
  files). The fetchers mask both; anything you write must too.
- `foF2 = 110 MHz` and `hmF2 < 150 km` records survive autoscaling. About 0.2%
  of records, but under a squared loss one of them outweighs thousands. The
  fetchers deliberately do not filter, so you must.
- GIRO's host (`lgdc.uml.edu`) intermittently returns 504, and its
  `DIDBGetValues` endpoint returns 404. Labels come from the NOAA mirror
  instead. `PyVALION.download_GIRO_parameters` does not work.
- `F_SH` is 34.6 MB at the full basis with 96 times and 50 stations. Truncation
  cuts that memory but barely cuts build time, which the Apex transform
  dominates.
- Station coverage is 7.6x uneven and only 49 stations have 9 or more years of
  2010-2020, so pooled averages measure a few mid-latitude sites.

## Style

Markdown in this repo uses no em dashes and plain ASCII typography.
`brain/objective.md` states the project and its experiments; it does not carry
status, timelines or background.
