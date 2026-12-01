# E012: latitude regime against distance in E010's transfer

Pre-registration, drafted 2026-11-22 after E010's results were seen, and
before any of its statistics is computed. Revised the same day with the user's
answers to its open questions (listed at the end). It freezes when the user
says to run. A change to anything below after that is a new experiment.
The user said to run it on 2026-11-30, and it ran unchanged.

Numbering: drafted as E011. On 2026-11-30 the user ran the storm-time
driver window as E011 instead, so this ran as E012, with its files renamed
from `draft_latitude_regime` to match.

Serves: E1, the transfer radius, as a follow-up to E010. Exploratory. It
reads E010's outputs and trains nothing.

Why exploratory: the latitude bands were drawn on E010's map after seeing
which stations lost, and every number here has been looked at as a per-
station gain. It can say which explanation fits better. It cannot confirm
one.

Question: E010's held-out network loses at 6 of 49 stations on foF2, and the
far stations are also the auroral, polar and equatorial ones. Is the gain
explained by distance to the nearest training station alone, or do those
stations fall below what distance predicts?

Hypotheses, each with the result that would refute it:

- H1, distance acts within mid latitudes. Among mid-latitude stations the
  held-out share falls with distance. Refuted if the Spearman correlation is
  not negative at p < 0.05.
- H2, regime beyond distance. High-latitude stations fall below the share
  that the mid-latitude distance trend predicts at their distance. Refuted
  if most of them lie inside or above its prediction interval.

Why it might mislead: no high-latitude station lies within 1,800 km of a
training station, and only 5 mid-latitude stations lie beyond 2,000 km, so
H2 compares 3 stations with an extrapolated trend. The user chose to keep
H2 as a hypothesis, flagged as weak for that reason. The 20 degree boundary
has 6 stations within 2 degrees of it.

## Fixed before running

Data: `data/e010/per_station.csv`, as committed in 5ab1023. Held-out arm
(LSO), rung 0 and the seen arm (S); years "all"; a station is scored with
at least 100 hours, as E010.

Gain: g = 1 - (RMSE_LSO / RMSE_rung0)^2 per station and seed, and the
median of the 3 seeds per station, as E010's transfer radius. d is the
distance to the nearest station in the other folds, from E010.

Bands, by the absolute quasi-dipole latitude QD, as the user chose: |QD| below 20 degrees is low, 60 or more
is high, the rest mid. QD from PyIRI's `sh_library.Apex`, the transform the
basis uses (a spherical-harmonic fit that takes no height), averaged over 1
January 2014 and 2019, the test years. Drafted counts: mid
42, low 4 (FZA0M, SAA0K, JI91J, HA419), high 3 (GA762, TR170, JB57N).
CAJ2M is -20.2 averaged, mid; it was -19.9 at the 2015 epoch the E010 map
used, low.

Analyses, foF2, all test hours:

- A, for H1. Spearman of g with d over mid-latitude stations, its two-sided
  p, and the sign in each seed alone. Holds if rho < 0 and p < 0.05.
- B, for H2. An ordinary least-squares line g = a + b d over mid-latitude
  stations, and its 95% prediction interval for a new station (t with n - 2
  degrees of freedom). Each high- and low-latitude station is placed below,
  inside or above the interval at its own d. For each band: "below the
  distance trend" if more than half its stations are below; "consistent
  with distance" if more than half are inside or above; otherwise mixed.
  H2 is about the high band; the low band is reported by the same rule.

Reported, not deciding:

- C. Least squares over all scored stations, g = a + b d + c_low + c_high,
  with 95% intervals from 2,000 bootstrap resamples of stations. Resamples
  that lack a band are dropped and counted.
- A and B for each seed alone.
- A and B for hmF2, and for foF2 and hmF2 on G1 storm hours.
- D, eastern Australia and New Zealand, described with no rule. The
  stations inside a fixed box, 10 to 50 degrees south and 140 to 180
  degrees east: BR52P, CB53N, CN53L, HO54K, NI63_ and TV51R. For each, its
  fold, d, QD, PyIRI's own foF2 and hmF2 RMSE, g and the seen share, against
  the medians of the other mid-latitude stations. PyIRI's RMSE is listed
  because a station where PyIRI is already good has less error to remove.
- The same for the seen network's share, as a check: if a band falls below
  the trend even when seen, the shortfall is not about transfer.
- Each band's stations with g, d and QD, and every station within 2 degrees
  of a band boundary.

Sanity checks, printed before any result. A failed check stops the run.

- 49 stations in E010's table, 3 seeds, and the scored counts E010 printed:
  49 for foF2 all hours, 47 for hmF2, 48 and 44 on G1 hours.
- d matches `data/e010/summary.json` to 1 km.
- QD drift between the two epochs is reported, and the band counts printed.

Outputs: `scripts/e012_latitude_regime.py` writes `data/e012/per_station.csv`
(param, class, station, band, qd, d, g by seed and median, g_seen),
`data/e012/summary.json` and `data/e012/run.log`. The figure,
`brain/experiments/E012_latitude_regime.png` from `scripts/e012_figure.py`,
plots g against d coloured by band, with the mid-latitude line and its
prediction interval. The figure script is written after the run.

Cost: seconds. Before freezing, the full path was exercised once on a copy
of E010's table with random RMSEs, in scratch, to catch code errors without
producing a real result. The smoke run on the real table prints checks and
bands only.

Date and model: drafted 2026-11-22, run 2026-11-30, Claude Opus 5.5. No
network trained.

Starting commit: drafted at 5ab1023. Run at fc6c0ee, with two stale status
lines in `state.md` and `brain_info.md` fixed and uncommitted.
`data/e010` is unchanged between 5ab1023 and fc6c0ee.

## Run, 2026-11-30

Change: none to the protocol. The files were renamed to E012, the script's
docstring and `--out` help were updated to the new names, and `run.log` was
written by piping the run through `tee`. Smoke run first, to scratch; its
check lines matched the draft's counts.

Dev check lines, pasted from `data/e012/run.log`:

```
check E010 table: 49 stations, seeds [0, 1, 2] -> match
check distances against E010 summary: max |difference| 0.000 km -> match
check scored stations foF2 all: 49 against E010's 49 -> match
check scored stations hmF2 all: 47 against E010's 47 -> match
check scored stations foF2 G1: 48 against E010's 48 -> match
check scored stations hmF2 G1: 44 against E010's 44 -> match
QD epochs (2014, 2019): max drift 1.04 degrees
bands: mid 42, low 4, high 3
foF2 all held-out A: mid-latitude stations 42, Spearman of share with distance -0.395 (p 0.0096) -> holds
foF2 all held-out B: mid-latitude line share = +0.359 -0.066 per 1000 km; 95% prediction interval for a new station
foF2 all held-out B high: GA762 d 3509 km share -0.343 vs [-0.162, +0.418] below; JB57N d 3626 km share -0.512 vs [-0.172, +0.412] below; TR170 d 1804 km share -0.381 vs [-0.031, +0.511] below -> below the distance trend
foF2 all held-out B low: FZA0M d 660 km share +0.372 vs [+0.046, +0.585] inside; HA419 d 2117 km share -0.202 vs [-0.053, +0.493] below; JI91J d 3543 km share +0.170 vs [-0.165, +0.416] inside; SAA0K d 660 km share +0.441 vs [+0.046, +0.585] inside -> consistent with distance
foF2 all seen B high: GA762 d 3509 km share -0.018 vs [-0.009, +0.417] below; JB57N d 3626 km share +0.558 vs [-0.018, +0.412] above; TR170 d 1804 km share +0.269 vs [+0.103, +0.502] inside -> consistent with distance
foF2 all seen B low: FZA0M d 660 km share +0.465 vs [+0.171, +0.568] inside; HA419 d 2117 km share +0.112 vs [+0.084, +0.485] inside; JI91J d 3543 km share +0.465 vs [-0.012, +0.416] above; SAA0K d 660 km share +0.473 vs [+0.171, +0.568] inside -> consistent with distance
foF2 all seed 0: A Spearman -0.382 (p 0.0124); B high below the distance trend, low consistent with distance
foF2 all seed 1: A Spearman -0.420 (p 0.0057); B high below the distance trend, low consistent with distance
foF2 all seed 2: A Spearman -0.402 (p 0.0083); B high below the distance trend, low consistent with distance
foF2 all C: share = +0.364 per_1000km -0.071 [-0.119, -0.035], low -0.046 [-0.408, +0.127], high -0.566 [-0.660, -0.422]; 142 of 2000 resamples dropped for a missing band
RULE H1 foF2: Spearman -0.395 (p 0.0096) -> holds
RULE H2 foF2: high band below the distance trend; low band consistent with distance (reported)
foF2 G1 held-out A: mid-latitude stations 41, Spearman of share with distance -0.453 (p 0.0029) -> holds
foF2 G1 held-out B high: GA762 d 3509 km share -0.095 vs [-0.135, +0.391] inside; JB57N d 3626 km share -0.464 vs [-0.143, +0.385] below; TR170 d 1804 km share -0.268 vs [-0.014, +0.477] below -> below the distance trend
foF2 G1 C: share = +0.354 per_1000km -0.072 [-0.127, -0.035], low -0.055 [-0.422, +0.195], high -0.414 [-0.582, -0.155]; 122 of 2000 resamples dropped for a missing band
hmF2 all held-out A: mid-latitude stations 41, Spearman of share with distance -0.239 (p 0.1328) -> not shown
hmF2 all held-out B high: GA762 d 3509 km share -0.124 vs [-0.313, +0.260] inside; JB57N d 3626 km share +0.171 vs [-0.319, +0.257] inside; TR170 d 1804 km share -0.272 vs [-0.230, +0.305] below -> consistent with distance
hmF2 all C: share = +0.115 per_1000km -0.046 [-0.104, +0.005], low -0.185 [-0.514, +0.023], high -0.052 [-0.310, +0.278]; 163 of 2000 resamples dropped for a missing band
hmF2 G1 held-out A: mid-latitude stations 38, Spearman of share with distance -0.365 (p 0.0243) -> holds
```

The operator check on 2026-11-30 at fc6c0ee: worst hmF2 relative error
3.06e-15, below 1e-10. All 14 tests pass. No network was trained here.

Results, foF2, all test hours:

- H1 holds. Among the 42 mid-latitude stations the held-out share falls
  with distance, Spearman -0.395, p 0.0096, and -0.38 to -0.42 in each seed
  alone, all p below 0.013. The line loses 0.066 of share per 1,000 km from
  0.36 at zero distance.
- H2 holds, as a weak result. All 3 high-latitude stations fall below the
  mid-latitude prediction interval at their own distance, in every seed:
  Tromso by 0.35 at 1,804 km, inside the range of mid-latitude distances,
  and Gakona and Jang Bogo by 0.18 and 0.34 beyond it. C puts the high band
  0.57 below the distance line, 95% interval 0.42 to 0.66.
- The seen network does not fall below the trend at high latitude: Jang
  Bogo is above it, Tromso inside, Gakona just below, -0.018 against a
  lower edge of -0.009. So the high-latitude shortfall is about transfer.
  The network can correct these stations when it trains on them, but the
  correction it learns elsewhere does not carry to them. Gakona is the
  exception; it gains little even when seen, as in E005.
- The low band is consistent with distance. Hainan alone is below, -0.20
  against a lower edge of -0.05; seen, it is inside at 0.11. Sao Luis,
  Fortaleza and Jicamarca transfer about as distance predicts.

Reported, not deciding:

- G1 storm hours give the same picture: H1's analogue holds (-0.453,
  p 0.0029), the high band is below, the low band consistent. Gakona is
  inside here.
- hmF2 shows no clear distance trend at mid latitudes on all hours (-0.239,
  p 0.13) and no high-band shortfall, but its held-out gain is small
  everywhere (line intercept 0.105), so there is little to fall short of.
- D, eastern Australia and New Zealand. The six stations' held-out foF2
  shares have median 0.08, against 0.31 at the other 36 mid-latitude
  stations, all six within 810 to 1,479 km of a training station. Seen,
  their median is 0.20 against 0.36. PyIRI is already better at four of
  them, foF2 RMSE 0.79 to 0.90 MHz against a median of 1.07. So part of
  the gap is less error to remove, which the seen network also meets, and
  part is transfer: Hobart removes 0.38 when seen and -0.06 held out.

Decision: distance alone does not explain E010's held-out losses. Within
mid latitudes the gain falls with distance; above 60 degrees QD the
held-out network does worse than PyIRI wherever it is, by more than
distance predicts, while the seen network does not. The 2,000 km reach
from E010 is a mid-latitude result. The final model's expected error at a
new site (state.md, next action 2) should be quoted by latitude band, and
for high latitudes it is worse than PyIRI until a high-latitude training
station is nearby. This raises the priority of the queued data task, more
high-latitude ionosondes. Whether to fall back to PyIRI above 60 degrees QD
in the final model is the user's choice. No decision is added; this record
is exploratory.

Not verified, at drafting:

- Whether quasi-dipole latitude is the right coordinate for the low band.
  The equatorial anomaly crests sit near 15 degrees magnetic, so a station
  at 13 degrees (Hainan) is near a crest while one at 0 (Jicamarca) is under
  the trough; one band treats them alike.
- Whether a straight line in d is the right trend. E010's bins were flat
  from 500 to 2,000 km and dropped beyond, which a line does not follow.
- E010 noted low gains at mid-latitude, nearby stations in southeastern
  Australia. Nothing here explains them.

Not verified, at the run:

- H2 rests on 3 stations. Gakona and Jang Bogo sit at 3,500 to 3,600 km,
  where the fit has no mid-latitude station between AS00Q at 2,691 km and
  Port Stanley at 5,596 km. Port Stanley, share -0.02, alone holds the
  line's far end. Tromso, at 1,804 km, sits among mid-latitude stations.
- Distance and latitude are still not separable at high latitudes. The
  seen-network check says the shortfall is not about the station being
  hard to correct, but it cannot say whether a nearby high-latitude
  training station would close it. Only more high-latitude data can.
- The bands were drawn after seeing E010, so this is exploratory, as
  stated at the top.

## Open questions, answered by the user on 2026-11-22

1. Bands: 20 and 60 degrees, QD averaged over the test years 2014 and 2019.
   CAJ2M is mid. The E010 map used the 2015 epoch, where CAJ2M is low; the
   map is unchanged.
2. H2: kept as a hypothesis, flagged as weak.
3. More high-latitude stations: queued in `state.md` as a data task, not
   started.
4. Eastern Australia and New Zealand: a descriptive item, D, in this record.
