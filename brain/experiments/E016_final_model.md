# E016: the final model, version 1

Serves: step 3 of the final-model plan in state.md. It trains the final
model of D20 on the final dataset (D17, D18, D19) and its five fold
networks, and reads them out on the validation years only. The test years
2023 and 2024 stay blank in this record; the scorecard reads them once,
afterwards.

Validation picked each network's stopping epoch, so a validation readout
is somewhat optimistic. It is a check that training worked and that the
model clears its bars before the test set is spent, not the final score.

Hypothesis: the final model removes error PyIRI's per-station offsets
cannot. On the validation years, the seen ensemble (5 seeds, mean
correction) has a lower median foF2 RMSE than rung 2 and beats it at k or
more of the n scored stations, k the smallest count a one-sided sign test
at 0.05 accepts (E005's rule). Refuted if it beats rung 2 at half of the
stations or fewer.

Secondary, same rule: the new-site ensemble (each station from the fold
network that never saw it, 3 seeds) beats rung 0 on validation foF2. And
both, for hmF2, against the same bars.

Fixed before running:

- Data: `scripts/final_data.py` with test labels blanked and D19's screen,
  103 stations, 2010 to 2024. Train and validation hours from
  `splits/v4.json`'s year axis; an hour is used only if every input and
  PyIRI exist.
- Model, inputs and training as D20: E005's `Net`, `train`, `masked_loss`
  and `standardize`, D12's 61 inputs from `final_data.inputs`, input
  standardization and D6's scale from train hours. The seen model trains
  seeds 0 to 4; each fold network seeds 0 to 2, with every label at its
  held-out stations blanked before training.
- Checks, before training, each stopping the run on a mismatch:
  - E015's pins: rung 0 and rung 2 validation medians, foF2 1.125 and
    1.077 MHz, hmF2 32.518 and 31.729 km, to the printed precision.
  - No test-year label is finite.
  - Mode 0 of the basis is 1 everywhere.
  - The untrained network's correction is 0.
  - A fold network sees no finite train or validation label at its
    held-out stations.
- Readouts, per station on validation hours, scored with at least 100
  hours: all validation hours, 2014, 2017, and the windows of v4's 32
  validation G1 events. Each seed alone and the ensemble. The seen
  ensemble against rungs 0, 2 and 3; the new-site ensemble against rungs 0
  and 1, rung 1 fitted without the fold (E015).
- Loss curves: train and validation loss by epoch, no test loss (D20),
  to `brain/experiments/training/E016_seen.png` and `E016_fold1.png` to
  `E016_fold5.png`.
- Saved for the scorecard: every network's weights, input statistics, D6
  scale and station list in `data/e016/`.

Run:

```bash
PYTHONPATH=src python3 scripts/e016_final_model.py --smoke --out <scratch>
PYTHONPATH=src python3 scripts/e016_final_model.py --out data/e016
```

Cost: 20 networks. E010 trained 18 at 49 stations in about 7 minutes; 103
stations and the longer record make each slower, so about 1 to 2 hours.

Date and model: written 2026-12-01, Claude Opus 5.5. Network variant D,
MLP, lmax 8, D12's inputs.

Starting commit: 93ba9e5, with D20 and this record uncommitted.

Run 2026-12-01, 38.6 min, Python 3.13.5, at 93ba9e5 with D20, this record
and the script uncommitted. Change: none from the protocol. The smoke run
(one seed, 3 epochs, seen and fold 1) passed every check first; its
readout is not a result.

Dev check lines, from `data/e016/run.log`:

```
D19 screen: dropped AS237 2014, daytime foF2 below 2 MHz in 61% of hours
D19 screen: dropped KB548 2014, daytime foF2 below 2 MHz in 28% of hours
D19 screen: dropped TK356 2014, daytime foF2 below 2 MHz in 21% of hours
D19 screen: dropped AS237 2015, daytime foF2 below 2 MHz in 30% of hours
check test-year labels finite: 0 -> match
check E015 pin rung 0 foF2: validation median 1.125 against 1.125 -> match
check E015 pin rung 2 foF2: validation median 1.077 against 1.077 -> match
check E015 pin rung 0 hmF2: validation median 32.518 against 32.518 -> match
check E015 pin rung 2 hmF2: validation median 31.729 against 31.729 -> match
check F_SH mode 0: max |value - 1| 0.00e+00
stations 103, inputs 61, train hours 90292, validation hours 17520, hours dropped for missing inputs or PyIRI 276
seen: train 90292 hours, val 17520; D6 scale foF2 1.201, hmF2 36.191; check finite train or val labels at held-out stations 0 -> match
check untrained network: max |correction| 0.00e+00
VAL seen: best validation loss by seed 1.5007, 1.5016, 1.5037, 1.4982, 1.5082; best epoch 6, 6, 4, 7, 5
fold1: train 90143 hours, val 17520; D6 scale foF2 1.202, hmF2 36.732; check finite train or val labels at held-out stations 0 -> match
check untrained network: max |correction| 0.00e+00
VAL fold1: best validation loss by seed 1.5236, 1.5218, 1.5170; best epoch 3, 4, 4
fold2: train 90276 hours, val 17520; D6 scale foF2 1.198, hmF2 35.740; check finite train or val labels at held-out stations 0 -> match
check untrained network: max |correction| 0.00e+00
VAL fold2: best validation loss by seed 1.5008, 1.4995, 1.5038; best epoch 7, 10, 8
fold3: train 90182 hours, val 17520; D6 scale foF2 1.193, hmF2 36.461; check finite train or val labels at held-out stations 0 -> match
check untrained network: max |correction| 0.00e+00
VAL fold3: best validation loss by seed 1.5190, 1.5153, 1.5147; best epoch 7, 9, 5
fold4: train 90277 hours, val 17520; D6 scale foF2 1.216, hmF2 36.242; check finite train or val labels at held-out stations 0 -> match
check untrained network: max |correction| 0.00e+00
VAL fold4: best validation loss by seed 1.5141, 1.5084, 1.5152; best epoch 7, 8, 5
fold5: train 82199 hours, val 17520; D6 scale foF2 1.195, hmF2 35.724; check finite train or val labels at held-out stations 0 -> match
check untrained network: max |correction| 0.00e+00
VAL fold5: best validation loss by seed 1.4333, 1.4266, 1.4303; best epoch 7, 4, 5
HYPOTHESIS foF2 seen: median 0.866 against rung 2 1.077, beats rung 2 at 80 of 84 (need 51) -> holds
SECONDARY foF2 new: median 0.895 against rung 0 1.125, beats rung 0 at 81 of 84 (need 51) -> holds
SECONDARY hmF2 seen: median 28.391 against rung 2 31.729, beats rung 2 at 63 of 69 (need 42) -> holds
SECONDARY hmF2 new: median 29.027 against rung 0 32.518, beats rung 0 at 61 of 69 (need 42) -> holds
```

Results, validation, medians across scored stations:

| Readout | Stations | Rung 0 | Rung 2 | Rung 3 | Seen model | Share removed | Beats rung 2 | New-site model | Share removed | Beats rung 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| foF2, all | 84 | 1.125 MHz | 1.077 | 1.055 | 0.866 | 0.381 | 80 | 0.895 | 0.344 | 81 |
| foF2, 2014 | 74 | 1.285 | 1.188 | 1.171 | 0.970 | 0.380 | 70 | 1.003 | 0.353 | 71 |
| foF2, 2017 | 69 | 0.913 | 0.891 | 0.849 | 0.714 | 0.391 | 66 | 0.728 | 0.345 | 62 |
| foF2, G1 | 83 | 1.175 | 1.138 | 1.096 | 0.917 | 0.404 | 80 | 0.931 | 0.375 | 80 |
| hmF2, all | 69 | 32.52 km | 31.73 | 30.31 | 28.39 | 0.196 | 63 | 29.03 | 0.145 | 61 |
| hmF2, G1 | 67 | 34.59 | 33.11 | 32.08 | 29.26 | 0.281 | 63 | 30.15 | 0.231 | 61 |

Share removed is the median share of rung 0's MSE. The seen model also
beats rung 3 at 79 of 84 stations on foF2.

- The hypothesis holds: the seen model beats rung 2 at 80 of 84 stations
  on validation foF2 (k 51), median 0.866 MHz against 1.077. It removes
  0.38 of PyIRI's foF2 MSE at the median station, against 0.03 for rung 2
  and 0.10 for rung 3.
- Every secondary holds. A station the network never saw keeps most of the
  gain: 0.344 against 0.381 on foF2, 0.90 of it, near E010's 0.86. hmF2
  transfers less well, 0.145 against 0.196 (0.74).
- The gain holds at solar maximum (2014, 0.38) and minimum (2017, 0.39),
  and is a little larger in G1 storm windows (0.40).
- Seeds agree: their foF2 medians span 0.875 to 0.883 and the ensemble,
  0.866, beats each. hmF2's span 28.46 to 28.98, ensemble 28.39.
- The curves (`brain/experiments/training/E016_*.png`) show most of the
  gain in the first epoch and the best validation loss at epoch 3 to 10;
  after it, train loss keeps falling and validation rises slowly, so early
  stopping cuts a mild overfit. Fold 5's validation loss (1.43) is lower
  than the others' (1.50 to 1.52). Each fold's loss is pooled over the
  stations it keeps, and fold 5 drops the most, 26, so the losses are over
  different stations and not comparable; why fold 5's set scores lower
  was not checked.

Decision: E016's networks are the final model, version 1, and go to the
scorecard (E017) unchanged. These are validation numbers, from the years
that chose each network's stopping epoch, so they are somewhat optimistic;
the test years decide. No decision is added.

Not verified, at the run:

- Whether the early stopping epoch is a sign that a smaller learning rate
  or more weight decay would generalize better. Not explored, by design:
  any change now would be a choice made on validation for a new version.
- Per-station results at the new SAO-placed stations and the polar cap
  are in `data/e016/per_station.csv` but are not summarized here; the
  scorecard reports them on the test years.

The scorecard's smoke run, on the validation years with test labels
blank, reproduced these validation medians from the saved networks
(foF2 0.866, hmF2 28.391) and matched every check.

