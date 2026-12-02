# E018: the release model, retrained through 2024, on fresh years

PARKED, not run (D21, 2026-12-01). This draft assumed NOAA labels for 2025
and 2026; the NOAA mirror stops in late 2024. Before it runs, rewrite the
data section for GIRO's `getbest` (`src/iricoeff/fetch_giro.py`), compare
GIRO with the NOAA labels on 2024 first, and restrict to the stations with
2025 data. Plan: `notes/release_plan.md`, "Follow-up: E018".

Serves: step 1 of the research release in `notes/release_plan.md` (D21).
It retrains D20's recipe on 2010 to 2024 and scores it, with E016's model
for comparison, on 2025 and January to October 2026, years no record has
read. Its rule picks the weights the release ships.

Why: E016's hmF2 correction misbehaves where the trailing 81-day F10.7
exceeds 157 sfu, its training maximum (E017, exploratory). Training
through 2024 extends that range to 231 sfu. 2025 has 149 days above 157
(maximum 197), inside the new range and outside the old one.

Hypothesis: adding 2023 and 2024 fixes the hmF2 extrapolation. On 2025
hours with a trailing 81-day F10.7 above 157 sfu, the retrained model
(v2) has a lower median hmF2 RMSE than E016's (v1) and beats it at k or
more of the n stations scored, k from a one-sided sign test at 0.05
(E005's rule). Refuted if v2 beats v1 at half the stations or fewer.

Guards, each failed if v1 beats v2 at k or more stations (a significant
loss), with k as above:

- foF2, all test hours.
- foF2 and hmF2 in 2026, the quieter year (trailing F10.7 108 to 150).

Ship rule: the release ships v2 if the hypothesis holds and no guard
fails; otherwise it ships v1 and the model card says to keep PyIRI's
hmF2 above a trailing F10.7 of 157 sfu.

Fixed before running:

- Data: `final_data.load` on `splits/v5.json` (v4's 103 stations and
  folds, years 2010 to 2026, train 2010 to 2024 less 2014 and 2017,
  validation 2014 and 2017, test 2025 and 2026), `data/labels_full`
  extended with 2025 and 2026 by `scripts/fetch_labels_2025.sh`, drivers
  `data/drivers_v5.parquet` (OMNI2 1999 to 2026; November 2026 is partial
  and December empty, so those hours drop as missing inputs). D19's screen
  applies to every year.
- Training as E016 (D20): seen model seeds 0 to 4, one network per fold
  with seeds 0 to 2, test labels blanked during training, train and
  validation loss curves only, to `brain/experiments/training/E018_*.png`.
  Weights to `data/e018/`.
- Each model standardizes inputs with its own saved statistics; v1 uses
  E016's, so it is exactly the model E017 scored.
- Checks, each stopping the run on a mismatch:
  - Rung 0 validation medians equal E015's pins (foF2 1.125 MHz, hmF2
    32.518 km): the validation hours are unchanged from v4.
  - E016's seen ensemble reproduces its validation medians (0.866 MHz,
    28.391 km) on this data, with its own statistics.
  - No test label is finite during training; the untrained network's
    correction is 0; fold networks see no held-out station label.
- Scoring, once, on test hours where every input and PyIRI exist, per
  station with at least 100 hours (50 for storm windows): rung 0, rung 2
  refitted on v5's train hours, v1 and v2 seen ensembles, and v1 and v2
  new-site ensembles (each station from the fold network that never saw
  it). Readouts: all test hours, 2025, 2026, 2025 above 157 sfu, G1 event
  windows, quiet hours (outside G1 windows, Kp below 5), quasi-dipole
  latitude bands and the polar cap as E017, and new sites by distance to
  the nearest training station as E017.
- Also reported, not deciding: v2 against rung 2 and v2 new-site against
  rung 0 with E017's sign-test rule, so the release has the same headline
  numbers as E017.

Run:

```bash
PYTHONPATH=src python3 scripts/make_splits_v3.py --version 5 --out splits/v5.json
PYTHONPATH=src python3 scripts/e018_release_model.py --smoke --out <scratch>
PYTHONPATH=src python3 scripts/e018_release_model.py --out data/e018
```

A smoke run trains one seed for 3 epochs, the seen model and fold 1, and
scores the validation years in place of the test years.

Cost: about 45 min (E016 took 39 min; the training set grows by two years).

Date and model: written 2026-12-01, Claude Opus 5.5. Network variant D,
MLP, lmax 8, D12's inputs.
