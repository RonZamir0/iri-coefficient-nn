---
name: resume-work
description: Orient a new session in iri-coefficient-nn and continue work to the standards earlier sessions set. Use at the start of any session in this repo, and whenever the user says to pick up, continue, resume, see what's next, run the next experiment, start an E00N, or asks what the project state is, even if they don't name the brain or this skill.
---

# Resume work on iri-coefficient-nn

The project's memory is `brain/`. Trust it over recollection, but verify numbers
you will build on.

## 1. Orient, in this order

1. `brain/brain_info.md`: map of the brain, key commands, record template.
2. `brain/state.md`: baseline, last result, next action, open questions.
3. `brain/decisions.md`: settled choices (D0, D1 and on) with evidence and scope.
   Do not reopen one without new evidence.
4. The newest records in `brain/experiments/`, and their figures.
5. `brain/objective.md` on a cold start or before changing an experiment.
6. Background as needed: `notes/method.md` for reasoning, `notes/prior_art.md`
   for literature, `notes/data_sources.md` for data traps.

## 2. Check before working

```bash
git log --oneline -5 && git status --short
PYTHONPATH=src python3 -m iricoeff.basis          # must stay below 1e-10
PYTHONPATH=src python3 -m pytest tests/ -q
ls data/                                          # gitignored, may be missing
```

If `data/` is missing, restore it from the archive in `snapshot/` (commands in
`README.md`); rebuild from source only what the snapshot lacks. If a number in the brain disagrees with what you measure,
say so and fix the brain rather than working around it.

## 3. Standards from earlier sessions

- Pre-register. Write the record's hypothesis, method and decision rule, with
  numeric cut points, before fetching or looking at that experiment's data. A
  run that cannot meet the rule is reported as inconclusive, not reinterpreted.
- Label anything decided after seeing results as exploratory, in its own script
  and its own block in the record. A changed rule is a new experiment.
- Records follow the template in `brain_info.md`: exact pasted output lines,
  deviations such as missing stations, and an honest "Not verified" list.
- Re-measure claims before relying on them, including ones in notes and plans.
  Earlier sessions found wrong counts, sizes and line numbers that way.
- One script per record, `scripts/eNNN_name.py`, writing to `data/eNNN/`.
  Figures go next to the record as `brain/experiments/ENNN_name.png`, made by
  `scripts/eNNN_figure.py`; load the dataviz skill first and look at the render.
- Every network trained, including re-runs of old records, logs the pooled
  train, validation and test loss after each epoch and draws them into
  `brain/experiments/training/ENNN_<run>.png`. Pass
  `monitor={"train": tr, "test": te}` to `e005_first_network.train` and call
  `scripts/training_plots.plot_training`. Test loss is for watching the fit
  only; it never drives early stopping or a rule. Smoke runs log no test
  loss and keep their plots out of the brain.
- Plot titles, legends and axis labels describe things in plain words
  ("network, all drivers"), never record codes such as arm D, NG, W1, rung 3
  or D6. Codes may stay in file names, logs and records.
- New decisions go in `decisions.md` as Decision, Evidence and Scope. Edit
  `objective.md` only to fix inconsistencies or follow a decision. Status lives
  only in `state.md`.
- Brain and notes style: short plain sentences, no bold, no em dashes, ASCII,
  wrapped near 80 columns.
- Never split data randomly, never give the network latitude or longitude, and
  never edit PyIRI. The full list is in `CLAUDE.md`.

## 4. Data access

- NOAA rate-limits with 429. Fetch one station at a time with `--parallel 4`,
  retrying with a growing pause, in the background.
- GIRO and GAMBIT often return 504. The fetchers fall back to pynasonde's
  coordinates; GAMBIT needs 15 s between requests.

## 5. Finish a session

Update `state.md` (last result, next action, open questions, and the date and
time with time zone on its Updated line) and, if what exists changed,
`CLAUDE.md` and `brain_info.md`. Commit only when the user asks, with a subject
line and a short body. Stop where the user said to stop, and
describe the next step instead of starting it.
