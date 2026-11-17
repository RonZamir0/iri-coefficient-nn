# E006: seasonal against driver skill, by dropping inputs

Pre-registration, drafted 2026-11-17 before any E006 code exists or any E006
network is trained. The question was prompted by E005's result, so it is a
follow-up chosen after seeing data. Its own rule is fixed here, before its
runs. Frozen 2026-11-17 on the user's confirmation, with all three arms. A
change to anything below is a new experiment.

Serves: E1 variant D and E3. It splits E005's gain between season and the
solar and geomagnetic drivers. Open question 1 in `state.md` asks whether the
residual's solar dependence is solar or seasonal; this bears on it.

Hypothesis: driver skill carries most of E005's gain. Without day-of-year, the
network keeps at least 80% of the full network's foF2 MSE reduction on the
year test (R_D >= 0.8 below). Refuted if it keeps half or less (R_D <= 0.5).
Between the two, the gain is mixed.

Why it might fail: PyIRI's errors may be largely seasonal, and day-of-year is
the cleanest seasonal signal E005 had. E005 reached most of its gain in epoch
1, which fits a simple, smooth function of either input.

## Fixed before running

Everything is as frozen in E005 except the inputs: the same labels, PyIRI, split,
basis, model, loss, optimizer, early stopping, seeds 0, 1 and 2, baselines and
scoring. The script imports E005's functions rather than copying them.

Arms, each trained with the 3 seeds:

- F, full: E005's 175 inputs. Trained again here, so every arm runs under the
  same code and machine.
- D, drivers only: F without the 2 day-of-year inputs, 173 inputs.
- S, season only: the 2 day-of-year inputs alone, so the network is a
  seasonal climatology of the correction.

Every arm trains and scores on E005's hours: those with all 175 inputs and a
PyIRI prediction. S has its inputs everywhere but uses the same hours, so the
arms differ only in what the network sees.

Quantities, foF2, year test, all test hours, stations with at least 100 test
hours:

- share_X: the median over stations of 1 - (RMSE_X / RMSE_rung0)^2, the
  median share of PyIRI's MSE that arm X removes. E005 printed this as
  "median share of rung-0 MSE removed".
- R_D = share_D / share_F and R_S = share_S / share_F, each computed within a
  seed (seed s of D over seed s of F), then the median of the 3 seeds.

Decision rule, applied once:

- Hypothesis holds if R_D >= 0.8, refuted if R_D <= 0.5, mixed otherwise.
- Day-of-year adds significant skill if F beats D at k or more of n scored
  stations in at least 2 of 3 seeds, with k from the one-sided sign test of
  E005 (31 at n = 49). It adds none if F beats D at n / 2 stations or fewer in
  at least 2 of 3 seeds. Otherwise inconclusive.

Reported, not deciding:

- E005's rule applied to D and to S against rung 2: does each kind of skill
  clear the bar alone?
- R_S, and the overlap R_S + R_D - 1. Above 0 the two arms explain some of
  the same error, for example drivers carrying season through the semiannual
  cycle of geomagnetic activity.
- F against S, counted as F against D is.
- Each test year alone. 2014's solar flux is above every training year, so
  the driver arm may matter more there.
- hmF2, by the same quantities.

Sanity checks, printed before any result:

- E005's checks, which the imported loader repeats: E002's 2015 rung 0, E004's
  year medians, F_SH mode 0 and the untrained network.
- The input counts are 175, 173 and 2.
- Arm F's per-seed foF2 test medians are compared with E005's 0.851, 0.839
  and 0.852 MHz. A mismatch does not stop the run, since all arms train under
  the same code, but it is reported, and the record uses this run's F.

Outputs: `scripts/e006_season_drivers.py` writes `data/e006/per_station.csv`,
`data/e006/summary.json` and each arm and seed's training curve. The figure,
per-station share of PyIRI's foF2 MSE removed by S, D and F, is
`brain/experiments/E006_season_drivers.png`, from `scripts/e006_figure.py`.

Date and model: drafted 2026-11-17, Claude Opus 5.5. Network variant D, MLP,
lmax 8, flattened 72 h driver window, with inputs ablated.

Starting commit: dcfab68, with this record frozen and the script uncommitted
in the working tree. The script ran unchanged from its smoke run.

Run: 2026-11-17 10:50 MST, Claude Opus 5.5, Apple M1 Pro CPU, Python 3.11.18,
torch 2.14.1. `PYTHONPATH=src python3 scripts/e006_season_drivers.py --out
data/e006`, log in `data/e006/run.log`. Total 5.9 min.

Change: none from the frozen design. Before the full run, a smoke run (one
seed, 3 epochs per arm) read out on the 2017 validation hours to test the
code. It printed R_D 0.875 on those hours. No test hour was read before the
full run. Best epochs: F 21, 7, 13; D 12, 13, 9; S 5, 18, 2.

Dev check lines:

```
check 2015 rung 0 foF2: n 271942, rmse 1.344 against E002 n 271942, rmse 1.344 -> match
check 2015 rung 0 hmF2: n 192290, rmse 32.299 against E002 n 192290, rmse 32.299 -> match
check E004 year rung 0 foF2: median 1.094 against 1.094 -> match
check E004 year rung 2 foF2: median 1.060 against 1.060 -> match
check E004 year rung 0 hmF2: median 30.559 against 30.559 -> match
check E004 year rung 2 hmF2: median 30.090 against 30.090 -> match
check F_SH mode 0: max |value - 1| 0.00e+00
check arm F inputs: 175 against 175 -> match; groups f107 4, f107_81 1, kp 24, dst 72, log1p_ae 72, doy 2
check arm D inputs: 173 against 173 -> match; groups f107 4, f107_81 1, kp 24, dst 72, log1p_ae 72
check arm S inputs: 2 against 2 -> match; groups doy 2
check untrained arm F: max |correction| on test hours 0.00e+00
check arm F seed 0 foF2 median 0.851 against E005 0.851 -> match
check arm F seed 1 foF2 median 0.839 against E005 0.839 -> match
check arm F seed 2 foF2 median 0.852 against E005 0.852 -> match
SHARE foF2 all seed 0: F 0.367, D 0.308, S 0.111; R_D 0.840, R_S 0.301; F beats D at 37 and S at 48 of 49
SHARE foF2 all seed 1: F 0.387, D 0.288, S 0.121; R_D 0.743, R_S 0.311; F beats D at 47 and S at 48 of 49
SHARE foF2 all seed 2: F 0.376, D 0.318, S 0.112; R_D 0.844, R_S 0.297; F beats D at 44 and S at 48 of 49
HYPOTHESIS foF2 all: R_D 0.840 (median of seeds) -> holds; R_S 0.301, overlap +0.141; day-of-year adds significant skill (F beats D at [37, 47, 44] of 49, need 31)
SECONDARY foF2 2014: R_D 0.792 (median of seeds) -> mixed; R_S 0.247, overlap +0.039; day-of-year adds significant skill (F beats D at [30, 38, 35] of 45, need 29)
SECONDARY foF2 2019: R_D 0.818 (median of seeds) -> holds; R_S 0.397, overlap +0.215; day-of-year adds significant skill (F beats D at [38, 35, 39] of 46, need 30)
E005 RULE foF2 arm D vs rung 2: 3 of 3 seeds pass -> holds
E005 RULE foF2 arm S vs rung 2: 3 of 3 seeds pass -> holds
SECONDARY hmF2 all: R_D 0.796 (median of seeds) -> mixed; R_S 0.441, overlap +0.237; day-of-year adds significant skill (F beats D at [37, 40, 44] of 47, need 30)
SECONDARY hmF2 2014: R_D 0.451 (median of seeds) -> refuted; R_S 0.371, overlap -0.178; day-of-year adds significant skill (F beats D at [23, 30, 26] of 33, need 22)
SECONDARY hmF2 2019: R_D 0.893 (median of seeds) -> holds; R_S 0.306, overlap +0.200; day-of-year adds significant skill (F beats D at [35, 34, 36] of 44, need 28)
E005 RULE hmF2 arm D vs rung 2: 3 of 3 seeds pass -> holds
E005 RULE hmF2 arm S vs rung 2: 3 of 3 seeds pass -> holds
```

foF2 medians against rung 2's 1.060 MHz and rung 3's 1.021, seeds 0, 1, 2:
F 0.851, 0.839, 0.852; D 0.904, 0.895, 0.889; S 1.007, 1.000, 1.000 MHz.
D beats rung 3 at 47, 47 and 48 of 49 stations; S at 23, 20 and 20.

Figure: `E006_season_drivers.png`, by `scripts/e006_figure.py`. Each station's
share for each arm is the median of its 3 seeds, so the medians drawn there,
F 0.38, D 0.30, S 0.12 on foF2, are not the per-seed shares the rule uses.

Decision: the hypothesis holds, but barely. R_D is 0.840 against a cut of
0.8, and one seed fell below it at 0.743. Drivers alone keep about 84% of
the full network's foF2 gain at the median station, and alone they still beat
rung 2 at 48 of 49 stations and rung 3 at 47 or 48. Day-of-year alone keeps
about 30%, enough to beat rung 2 at 34 to 36 stations but not rung 3.

Both kinds of skill are real. Day-of-year adds significant skill on top of
the drivers: F beats D at 37, 47 and 44 of 49 stations. R_D + R_S is 1.14, so
the two arms roughly overlap by 14% of the gain, consistent with the drivers
carrying some seasonal signal. E005's network is therefore mostly a driver
model with a smaller seasonal term, not a seasonal climatology in disguise.

Secondary, not deciding: in 2014, the high-flux year, the driver share falls
to 0.79 on foF2 and 0.45 on hmF2, with seed spread of 0.36 to 0.71 on hmF2.
So in solar conditions outside training, day-of-year matters more, or the
drivers extrapolate worse. This record cannot tell those apart.

Next: E008, transfer to held-out stations, keeps day-of-year. This result
gives no reason to drop it. Its window is set by D12, decided after E007.

Not verified, after the run:

- Which drivers carry the skill. F10.7 and its 81-day mean are slow and may
  act as a solar-cycle clock, while Kp, Dst and AE are fast. Dropping groups
  one at a time would separate them; not run.
- Whether D recovers season from the drivers. The overlap of +0.14 is
  consistent with that but does not show it.
- R_D sits within one seed's noise of the cut. Seed 1 alone gives 0.743,
  which would read as mixed.

Not verified, at drafting:

- Whether the drivers can stand in for season. Geomagnetic activity has a
  semiannual cycle, so D may recover part of the seasonal signal, which would
  raise R_D. The overlap term measures this only indirectly.
- S has far fewer weights in its first layer, 2 x 64 against 175 x 64. Its
  capacity for a smooth function of one angle is still ample.
- The 80% and 50% cut points are judgment calls, not derived.
- Seed-to-seed spread in E005's share was 0.367 to 0.387, so R_D carries
  about 0.05 of noise from F alone.
