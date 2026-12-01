# E013: which geomagnetic index carries the storm skill

Pre-registration, drafted 2026-11-30 before any full run of its script.
Frozen 2026-11-30, before the full run, with the user's answers to the
drafting questions: no favoured index (the rule below is symmetric), the cut
points as drafted, and the number E013. A change to anything below after
that is a new experiment. The script is `scripts/e013_index_ablation.py`.

Serves: E3's storm readout, on what the window holds rather than how long it
is, and open question 1 in `state.md` (which drivers). The user asked for it
on 2026-11-30, first in their order. E008 and E009 found that dropping Kp,
Dst and AE together removes most of the network's storm skill: on the 58
held-out G1 storms, E009's all-drivers network removes 0.31 to 0.33 of
PyIRI's foF2 MSE and the network without the three removes 0.18 to 0.19.
This record asks which of the three carries that difference. It also bears
on open question 9: AE has no real-time archive and is provisional through
2020, so a model that does not need it is easier to run as a nowcast (D11).

Hypothesis: no index is favoured. On the 58 held-out G1 storms of
`splits/g1_v1.json` (D13, D14), the result is which pattern the three
indices show on foF2: one index carries the storm skill, two or more carry
it redundantly, only the combination carries it, or mixed. Each index gets
the same two tests, defined below. There is no single refutation; a mixed
pattern or a failed precondition is reported as inconclusive.

The draft named Dst as the primary hypothesis. The user replaced it with
this symmetric rule on 2026-11-30, after the drafter reported that a
3-epoch smoke readout on validation storms leaned towards Kp and AE. The
symmetric rule favours none, so it does not follow that lean.

Why Dst might carry it: its 24 hourly lags trace the ring current through
the main phase and the start of recovery, so they tell the network where in
a storm an hour falls. Kp in D12's window is 8 three-hour blocks, coarser.

Why Kp or AE might: they measure high-latitude energy input, the heating
that drives the thermospheric composition change behind foF2's negative
phase. Dst follows that input with a lag and responds to the ring current,
not to the auroral zone. Kp defines the G1 events themselves, so Kp alone
may know most of what the window needs.

## Redundancy between the indices

The three indices are correlated, so dropping one can cost little because
another stands in. Measured from the drivers only, over this split's 76,178
train hours, Spearman correlation between the hourly values is 0.76 for Kp
with log(1 + AE), -0.46 for Kp with Dst and -0.49 for Dst with log(1 + AE).
Inside the 87 training G1 windows (6,932 hours) they are 0.81, -0.48 and
-0.48. So Kp and AE are close substitutes and Dst is the most distinct.

The design answers this by training every subset of the three, 8 arms, and
by asking two separate questions of each index:

- Sufficient: does the index alone, with F10.7 and day-of-year, recover
  most of the all-drivers gain?
- Needed: does the all-drivers network beat the one without that index? An
  index can be sufficient and not needed, which is what substitution looks
  like.

## Fixed before running

Everything is as E009's arm D: the G1 split, D12's 61 inputs, E009's hours
(all 61 inputs and a PyIRI prediction present), one standardization per
index over this split's train hours and 24 h of lags, E005's model, loss
(D6), optimizer, batch, epochs, patience, early stopping on the 30
validation storms with epoch 0 a candidate, seeds 0, 1 and 2. Each arm keeps
a subset of E009's standardized columns and nothing else changes, so every
arm trains and scores on the same hours, and arms D and NG repeat E009's
arms D and NG.

| Arm | F10.7, 81-day mean, day-of-year | Kp blocks | Dst hours | log(1 + AE) hours | Inputs |
|---|---|---|---|---|---|
| D | 2, 1, 2 | 8 | 24 | 24 | 61 |
| noKp | 2, 1, 2 | | 24 | 24 | 53 |
| noDst | 2, 1, 2 | 8 | | 24 | 37 |
| noAE | 2, 1, 2 | 8 | 24 | | 37 |
| Kp | 2, 1, 2 | 8 | | | 13 |
| Dst | 2, 1, 2 | | 24 | | 29 |
| AE | 2, 1, 2 | | | 24 | 29 |
| NG | 2, 1, 2 | | | | 5 |

24 networks in all. The script imports E005's, E007's, E008's, E009's and
E011's functions rather than copying them.

The arms differ in input count, from 5 to 61, at a fixed hidden width of 64.
A smaller arm is not handicapped by capacity, since E009's 5-input network
already trains to a stable validation loss, but a 61-input arm has more
room to overfit. Early stopping on validation covers this, as it did for
E006 and E007.

Scoring: held-out G1 test hours, RMSE per station, a station scored with at
least 50 hours (E004's storm minimum), medians across stations, never a
pooled RMSE.

Quantities, each within a seed:

- share_X: the median over stations of 1 - (RMSE_X / RMSE_rung0)^2, as
  E006 and E009.
- gain_D = share_D - share_NG: the storm skill the three indices add
  together. E009 measured 0.12 to 0.14 for it on these storms.
- R_I = (share_I - share_NG) / gain_D, for index I in Kp, Dst, AE: the
  fraction of the gain that index recovers alone.
- L_I = (share_noI - share_NG) / gain_D: the fraction left without index I.
  1 - L_I is what that index adds that the other two cannot replace.

Each ratio is computed within a seed (seed s of one arm over seed s of the
others), then the median of the 3 seeds is taken.

Decision rule, foF2, all test hours, applied once:

- Precondition: gain_D >= 0.05 in at least 2 of 3 seeds. Otherwise every
  outcome below is inconclusive, since the ratios divide by gain_D.
- Each of Kp, Dst and AE gets the two labels below, and the pattern read
  from them is the record's result.

- Sufficient: R_I >= 0.8 "carries it alone", R_I <= 0.5 "does not carry it
  alone", otherwise "partial".
- Needed: D beats noI at k or more of n scored stations in at least 2 of 3
  seeds, k from E005's one-sided sign test (31 at n = 49, 30 at n = 47 or
  48). Not needed if D beats noI at n / 2 or fewer in at least 2 of 3
  seeds. Otherwise inconclusive.
- Pattern, read from those two labels: one index sufficient and no other
  index needed means that index carries the storm skill; two or more
  sufficient with none needed means they are redundant and substitute for
  each other; none sufficient means the combination carries it. Anything
  else is described in the record as mixed.

What it changes. This record decides nothing about D12's inputs by itself.
If one index carries the storm skill, or AE is sufficient-redundant and not
needed, the next action is a proposal to the user for the final model's
inputs (the second item in their order), weighed against open question 9's
real-time availability. If the pattern is that the combination carries it,
D12's inputs stand for the final model.

Reported, not deciding:

- Paired counts between every pair of arms, in particular each index alone
  against NG (does it add significant skill alone) and D against each index
  alone.
- share_X for every arm and seed, with 95% intervals from 1,000 resamples
  of the 58 test events (E008's boot_share).
- By storm phase, as E011: before the peak (-24 to 0 h), the first day (0
  to 24 h) and recovery (24 to 72 h), each hour assigned to the nearest
  held-out peak whose window contains it. For each phase, R_I, L_I, the two
  labels and the pattern, over stations with 50 hours or more in that
  phase. One would expect AE and Kp to matter most on the first day and Dst
  most in recovery; this is not a hypothesis of the record.
- hmF2 by the same quantities, rule and pattern.
- Counts against rungs 0 to 3, fitted on this split's train hours.
- Best validation loss and epoch of every network. If the final model must
  choose inputs, it chooses on these validation losses and on availability,
  never on this record's test numbers.

Multiplicity: 3 indices times 2 questions times 4 phases times 2 parameters
are read out, each at a one-sided 0.05 sign test or a fixed ratio cut, with
no correction. Only the foF2 pattern on all test hours decides; the rest is
reported.

Training curves: every network logs its loss over the whole train,
validation and test sets after every epoch, drawn into
`brain/experiments/training/E013_<arm>.png` (the script's `--tag`) with
titles in plain words, such as "network, F10.7, day of year and Dst". Test
loss is for watching the fit only.

Sanity checks, printed before any result; a failure stops the run:

- E005's checks by the shared code: E002's 2015 rung 0, E004's year and
  storm medians, F_SH mode 0.
- E009's checks on the G1 split: 175 events, 87, 30 and 58, peaks
  recomputed from Kp, and the hour counts by label.
- Input counts 61, 53, 37, 37, 13, 29, 29 and 5, and each arm's input
  groups printed.
- Each untrained network matches rung 0.
- Reported, not stopping: arms D and NG's per-seed foF2 test medians against
  E009's (D 0.956, 0.945, 0.937 MHz; NG 1.056, 1.065, 1.042). They should
  match exactly on Python 3.13.5 and torch 2.14.0, the machine E009 ran on.
  On the other machine they may differ in the last digit, and the record
  uses this run's arms.

Outputs: the script writes `data/e013/per_station.csv`,
`data/e013/summary.json`, and each network's curve and model (24 models,
about 1.7 MB, inside the few-MB guide in `brain_info.md`). The figure,
written after the run by `scripts/e013_figure.py`, shows foF2 R_I and L_I
for each index by storm phase, with the seed spread.

Run:

```bash
PYTHONPATH=src python3 scripts/e013_index_ablation.py --tag E013 --out data/e013
PYTHONPATH=src python3 scripts/e013_index_ablation.py --smoke --out <scratch>
```

Cost: 24 networks. E009's 6 took 6.2 min in all, about 0.6 to 1.1 min per
network, and loading takes about 1.5 min. So about 25 to 30 min; longer if
the machine is shared, as E011's slowest network took 11 min.

Date and model: drafted 2026-11-30, Claude Opus 5.5. Network variant D,
MLP, lmax 8, D12's 1-day window cut by arm as above. Run 2026-11-30, 20.1 min, on Python 3.13.5 and torch 2.14.0.

Starting commit: fc6c0ee, with E012 and this record's freeze uncommitted.

Change: none from the frozen protocol. The full run was not preceded by a
second smoke run after the rule was made symmetric; the edit touched only
the final print, and the script was compile-checked. `run.log` was written
by redirecting the run's output.

Dev check lines, from `data/e013/run.log`. Every sanity check matched,
including E002's 2015 rung 0, E004's medians, the 8 input counts and the
untrained networks. Arms D and NG reproduce E009's per-seed medians exactly.

```
check G1 split events: {'events': 175, 'train': 87, 'val': 30, 'test': 58} against {'events': 175, 'train': 87, 'val': 30, 'test': 58}, peaks recomputed from Kp equal -> match
check G1 split hours: {'train': 76178, 'val': 2865, 'test': 5626, 'gap': 11763} against {'train': 76178, 'val': 2865, 'test': 5626, 'gap': 11763} -> match
SHARE foF2 all seed 0: 49 stations; rung 0 median 1.190 MHz; D 0.956 share +0.310, noKp 0.972 share +0.314, noDst 0.963 share +0.322, noAE 0.979 share +0.312, Kp 0.978 share +0.296, Dst 0.967 share +0.299, AE 0.967 share +0.288, NG 1.056 share +0.179; gain D over NG +0.131; R_Kp 0.888, R_Dst 0.916, R_AE 0.831, L_Kp 1.031, L_Dst 1.088, L_AE 1.014
SHARE foF2 all seed 1: 49 stations; rung 0 median 1.190 MHz; D 0.945 share +0.334, noKp 0.949 share +0.322, noDst 0.960 share +0.317, noAE 0.979 share +0.299, Kp 0.982 share +0.286, Dst 0.997 share +0.291, AE 0.982 share +0.293, NG 1.065 share +0.185; gain D over NG +0.149; R_Kp 0.682, R_Dst 0.711, R_AE 0.728, L_Kp 0.923, L_Dst 0.888, L_AE 0.764
SHARE foF2 all seed 2: 49 stations; rung 0 median 1.190 MHz; D 0.937 share +0.324, noKp 0.970 share +0.306, noDst 0.980 share +0.300, noAE 0.973 share +0.309, Kp 0.977 share +0.292, Dst 0.988 share +0.294, AE 0.965 share +0.308, NG 1.042 share +0.189; gain D over NG +0.135; R_Kp 0.759, R_Dst 0.774, R_AE 0.879, L_Kp 0.869, L_Dst 0.822, L_AE 0.885
VAL arm D: best validation loss by seed 1.8056, 1.8043, 1.8021; best epoch 14, 25, 13
VAL arm noKp: best validation loss by seed 1.8052, 1.8069, 1.8066; best epoch 20, 15, 21
VAL arm noDst: best validation loss by seed 1.7971, 1.7871, 1.7907; best epoch 19, 37, 24
VAL arm noAE: best validation loss by seed 1.8497, 1.8356, 1.8338; best epoch 7, 37, 9
VAL arm Kp: best validation loss by seed 1.8441, 1.8510, 1.8472; best epoch 22, 10, 19
VAL arm Dst: best validation loss by seed 1.8559, 1.8724, 1.8600; best epoch 22, 12, 13
VAL arm AE: best validation loss by seed 1.8116, 1.8126, 1.8071; best epoch 19, 21, 26
VAL arm NG: best validation loss by seed 2.1210, 2.1115, 2.1173; best epoch 16, 10, 7
check arm D seed 0 foF2 median 0.956 against E009 0.956 -> match
check arm D seed 1 foF2 median 0.945 against E009 0.945 -> match
check arm D seed 2 foF2 median 0.937 against E009 0.937 -> match
check arm NG seed 0 foF2 median 1.056 against E009 1.056 -> match
check arm NG seed 1 foF2 median 1.065 against E009 1.065 -> match
check arm NG seed 2 foF2 median 1.042 against E009 1.042 -> match
RULE foF2 all Kp: R_Kp 0.759, L_Kp 0.923 (medians of seeds) -> partial; D beats noKp at [37, 39, 43] of 49 (need 31) -> needed; Kp beats NG at [49, 46, 48]; D beats Kp at [33, 47, 40]
RULE foF2 all Dst: R_Dst 0.774, L_Dst 0.888 (medians of seeds) -> partial; D beats noDst at [31, 35, 39] of 49 (need 31) -> needed; Dst beats NG at [47, 44, 39]; D beats Dst at [38, 47, 47]
RULE foF2 all AE: R_AE 0.831, L_AE 0.885 (medians of seeds) -> carries it alone; D beats noAE at [35, 38, 44] of 49 (need 31) -> needed; AE beats NG at [48, 45, 48]; D beats AE at [33, 45, 39]
RESULT foF2 all: pattern: mixed, described in the record
SECONDARY foF2 before: pattern: mixed, described in the record
RULE foF2 day1 Dst: R_Dst 0.628, L_Dst 1.016 (medians of seeds) -> partial; D beats noDst at [11, 15, 26] of 49 (need 31) -> not needed; Dst beats NG at [40, 32, 35]; D beats Dst at [24, 43, 46]
SECONDARY foF2 day1: pattern: mixed, described in the record
RULE foF2 recovery Dst: R_Dst 0.772, L_Dst 0.822 (medians of seeds) -> partial; D beats noDst at [40, 38, 48] of 49 (need 31) -> needed; Dst beats NG at [47, 42, 38]; D beats Dst at [32, 37, 44]
SECONDARY foF2 recovery: pattern: no single index carries it; the combination does
RULE hmF2 all AE: R_AE 0.787, L_AE 0.739 (medians of seeds) -> partial; D beats noAE at [37, 41, 34] of 48 (need 31) -> needed; AE beats NG at [47, 46, 48]; D beats AE at [29, 36, 36]
SECONDARY hmF2 all: pattern: no single index carries it; the combination does
SECONDARY hmF2 before: pattern: AE carries the storm skill
SECONDARY hmF2 day1: pattern: mixed, described in the record
SECONDARY hmF2 recovery: pattern: no single index carries it; the combination does
```

The operator check on 2026-11-30 at fc6c0ee: worst relative error 3.06e-15,
below 1e-10. All 14 tests pass.

Results, foF2, all 58 held-out G1 storms:

- The precondition holds: the three indices together add 0.131, 0.149 and
  0.135 of PyIRI's MSE over the network without them, all above 0.05.
- The result is mixed. Any one index alone recovers most of the storm
  skill: R is 0.76 for Kp, 0.77 for Dst and 0.83 for AE, medians of seeds,
  so AE "carries it alone" by the cut and Kp and Dst are "partial". Yet all
  three are needed: the all-drivers network beats each drop arm at 37 to
  43 (no Kp), 31 to 39 (no Dst) and 35 to 44 (no AE) of 49 stations, every
  seed at or above 31. Dropping one index costs only 0.08 to 0.12 of the
  skill (L 0.89 to 0.92), but it costs it at most stations.
- So the storm skill is mostly shared between the indices, and each adds a
  small part of its own. No index can be dropped for free, and none is
  essential: the cost of losing any one is about a tenth of the storm skill.

Reported, not deciding:

- By phase, foF2. On the first day after the Kp peak, Kp alone and AE alone
  each keep all the skill (R 1.16 and 1.10), and Dst is not needed (the
  all-drivers network beats no-Dst at 11, 15 and 26 of 49). In recovery, 24
  to 72 h, no index carries it alone and Dst is the most needed (40, 38
  and 48 of 49, L_Dst 0.82). The day before the peak, AE alone keeps 0.84.
  That fits energy input (AE, Kp) driving the first day and the ring
  current (Dst) tracking recovery, but phases are not the rule and seed
  spread is wide: AE alone in recovery ranges 0.20 to 0.71.
- hmF2: no single index carries it; the combination does. AE is the only
  index clearly needed (37, 41 and 34 of 48) and keeps the most alone,
  0.79. Without AE the hmF2 storm skill falls to 0.74 of the total.
- Validation loss disagrees with test on Dst. The network without Dst has
  the lowest validation loss of all arms, 1.787 to 1.797, against 1.802 to
  1.806 for all drivers, while on the test storms all drivers beat no Dst
  at 31 to 39 of 49 stations. The 30 validation storms hold 2,865 hours.
  Without AE has the worst validation loss of the drop arms.

Decision: D12's inputs stand. All three indices are needed on foF2, and
the record's rule gives no reason to drop one. For the final model this
means keeping Kp, Dst and AE. If AE quicklook is unavailable in real time
(open question 9), a network on Kp and Dst keeps about 0.89 of the foF2
storm skill and 0.74 of hmF2's, so it is a workable fallback, not a free
one. The record's own text says the final model chooses inputs on
validation losses and availability, never on these test numbers; on
validation, dropping Dst looks slightly better, which conflicts with test
and is noted for that decision rather than acted on here. No decision is
added to `decisions.md`.

Not verified, at the run:

- Whether 3 seeds are enough. The "needed" counts for Dst sit at the edge
  (31 in seed 0), and the phase ratios span up to 0.5 across seeds.
- Why validation prefers dropping Dst. It may be the 30 validation storms'
  mix, or Dst's 24 inputs overfitting; not separated.


Smoke run, 2026-11-30, at drafting: one seed, 3 epochs per arm, validation
storms only, 2.1 min, into the session scratchpad and then deleted. Every
sanity check matched; the input counts and groups were as the table above;
the readout and the rule ran in every phase. Run twice, after a fix to
printing and to the seed majority in a one-seed run, with identical
numbers. The rule's cut points, the arms and the primary index (Dst) were
written in the script before the smoke run. The smoke readout is 3 epochs
on validation storms and is not a result.

Not verified, at drafting:

- Whether a 0.05 floor on gain_D is right. E009 found 0.12 to 0.14, so it
  should be met, but a ratio with a small denominator is noisy, and E011
  found seed spread as large as its effects.
- Hand-built summaries such as dDst/dt or hours since the Dst minimum (E3's
  third rung). This record only removes whole indices.
- Overlapping G1 windows, as E011: in a run of close events one event's
  recovery is the next one's "before peak".
- The G1 test events include some major Dst storms (763 test hours inside
  Dst windows, E009). Dst may matter more there; not separated.
- Real-time index quality. This uses final Dst and provisional AE from
  OMNI2, not the quicklook values a nowcast would see (open question 9).
