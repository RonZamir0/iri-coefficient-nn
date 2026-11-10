# E002: short-range decorrelation

Serves: the gate from objective.md, completing E001.

Hypothesis: measured directly at 100 to 2,000 km, PyIRI's foF2 error
decorrelates slowly enough for a low-order coefficient correction. E001 could
only extrapolate below 2,376 km. Fixed before running:

- Stations: every usable station with 2015 data, 47 with a 2015 directory.
- Labels, bounds, hourly grid, PyIRI and residual: as in E001.
- Model: r(d) = c + a exp(-d / L), fitted to every pair with at least 500 common
  hours and more than 20 km apart. c is the floor E001 found, c + a the
  correlation extrapolated to zero distance.
- Decision on L, with the E001 cut points: 1,450 km or more proceed, 460 to
  1,450 km marginal, under 460 km refuted. The 95% interval comes from 200
  bootstrap resamples of days. If the interval spans two bands, the result is
  reported as the band of the point estimate, qualified by the interval.
- Validity: the result counts only if at least 20 fitted pairs are under 1,000 km.
  Otherwise it is inconclusive.
- Co-located pairs, under 20 km apart, are reported separately and not fitted:
  MA155 and MO155 at Moscow, WI937 and WP937 at Wallops Island. Their
  correlation is the ceiling any pair can reach given instrument noise.
- Secondary, not deciding: the day-to-day anomaly, hmF2, quiet against storm
  hours, and pairs with both stations under 30 degrees latitude against both at
  30 or more.

Date and model: 2026-11-10. Claude Opus 5.5. No network trained.

Starting commit: 4854f99.

Change: new `scripts/e002_short_range.py`, which reuses the E001 functions and
fits the floor model. 2015 labels fetched for 28 more stations. JB57N has a 2015
directory but no data, so 46 stations ran, not 47.

Dev check lines:

```
stations 46: AS00Q AT138 AU930 BC840 BP440 BR52P CAJ2M CB53N CN53L CS31K DB049 DW41K EA036 EB040 EG931 FF051 FZA0M GM037 GR13L HA419 HE13N HO54K IC437 JI91J JJ433 JR055 LM42B LV12P MA155 MO155 MZ152 ND61R NI63_ OK426 PA836 PE43K PQ052 PRJ18 PSJ5J RL052 RO041 SAA0K SJJ18 TV51R WI937 WP937
foF2: 419245 records kept, 7 removed by bounds (1.0, 20.0)
hmF2: 328092 records kept, 962 removed by bounds (150.0, 600.0)
foF2 residual: n 271942, mean -0.161, std 1.334, rmse 1.344
hmF2 residual: n 192290, mean +5.563, std 31.816, rmse 32.299
co-located MA155-MO155 2 km: r +0.96 over 6498 hours
co-located WI937-WP937 8 km: r +0.81 over 1752 hours
foF2 residual: 1001 pairs, 24 under 1,000 km; c +0.21, a 0.88, c+a 1.09, L 1,936 km (95% 1,830 to 2,049)
    mean r by km  20-250: +0.89 (n 3); 250-500: +0.86 (n 4); 500-1000: +0.80 (n 17); 1000-2000: +0.67 (n 59); 2000-3000: +0.46 (n 48); 3000-5000: +0.31 (n 47); 5000-10000: +0.23 (n 372); 10000-20100: +0.21 (n 451)
foF2 anomaly: 1000 pairs, 24 under 1,000 km; c +0.20, a 0.84, c+a 1.04, L 2,018 km
    mean r by km  20-250: +0.86 (n 3); 250-500: +0.83 (n 4); 500-1000: +0.77 (n 17); 1000-2000: +0.64 (n 59); 2000-3000: +0.45 (n 48); 3000-5000: +0.30 (n 47); 5000-10000: +0.23 (n 372); 10000-20100: +0.19 (n 450)
hmF2 residual: 536 pairs, 20 under 1,000 km; c +0.10, a 0.58, c+a 0.68, L 2,120 km
    mean r by km  20-250: +0.69 (n 2); 250-500: +0.57 (n 4); 500-1000: +0.49 (n 14); 1000-2000: +0.42 (n 46); 2000-3000: +0.28 (n 34); 3000-5000: +0.14 (n 23); 5000-10000: +0.14 (n 271); 10000-20100: +0.07 (n 142)
foF2 quiet: 997 pairs, 24 under 1,000 km; c +0.22, a 0.88, c+a 1.09, L 1,909 km
    mean r by km  20-250: +0.89 (n 3); 250-500: +0.85 (n 4); 500-1000: +0.80 (n 17); 1000-2000: +0.67 (n 59); 2000-3000: +0.46 (n 48); 3000-5000: +0.31 (n 47); 5000-10000: +0.23 (n 371); 10000-20100: +0.22 (n 448)
foF2 storm: 894 pairs, 24 under 1,000 km; c +0.17, a 0.89, c+a 1.06, L 2,278 km
    mean r by km  20-250: +0.90 (n 3); 250-500: +0.89 (n 4); 500-1000: +0.81 (n 17); 1000-2000: +0.66 (n 55); 2000-3000: +0.48 (n 42); 3000-5000: +0.32 (n 37); 5000-10000: +0.20 (n 327); 10000-20100: +0.17 (n 409)
foF2 both under 30 deg: 132 pairs, 2 under 1,000 km; c +0.14, a 0.71, c+a 0.85, L 2,609 km
    mean r by km  20-250: +0.77 (n 1); 500-1000: +0.72 (n 1); 1000-2000: +0.69 (n 3); 2000-3000: +0.41 (n 8); 3000-5000: +0.26 (n 20); 5000-10000: +0.23 (n 28); 10000-20100: +0.14 (n 71)
foF2 both 30 deg or more: 390 pairs, 17 under 1,000 km; c +0.26, a 0.74, c+a 1.00, L 2,516 km
    mean r by km  20-250: +0.94 (n 2); 250-500: +0.86 (n 4); 500-1000: +0.84 (n 11); 1000-2000: +0.68 (n 48); 2000-3000: +0.53 (n 27); 3000-5000: +0.47 (n 7); 5000-10000: +0.30 (n 152); 10000-20100: +0.26 (n 139)
GATE: foF2 L = 1,936 km, 24 fitted pairs under 1,000 km -> proceed
      interval bands: proceed to proceed
```

Figure: `E002_short_range.png`, from `scripts/e002_figure.py`.

Decision: the gate passes on direct measurement, and the project proceeds. PyIRI's
foF2 error is shared between nearby stations almost as strongly as between two
instruments at one site: 0.89 at 20 to 250 km against 0.81 and 0.96 for the
co-located pairs. It falls to 0.67 at 1,000 to 2,000 km and settles on a floor
near 0.21 beyond 5,000 km. The fitted e-folding length is 1,936 km, and both ends
of its interval are in the proceed band. The day-to-day anomaly, storm hours and
quiet hours give the same shape, so the shared error is not only a shared
climatological bias.

Three consequences for the design:

- A length near 1,900 km sits between the objective's comfortable 3,000 km and
  marginal 700 km. lmax 8 resolves about 2,200 km and lmax 13 about 1,400 km, so
  the truncation sweep should cover at least 8 to 13, and lmax 8 alone may be
  too coarse.
- hmF2 is shared far less: about 0.5 to 0.7 under 1,000 km, with c + a of 0.68.
  If the error is a shared part plus an independent part, that correlation is
  the shared share of the variance: about 50 to 70% for hmF2 against about 90%
  for foF2. Expect smaller hmF2 gains than foF2 gains.
- PyIRI's residual spreads over the 46 stations are 1.33 MHz in foF2 and 31.8 km
  in hmF2, for the D6 scaling.

Next action: the D8 pull of GAMBIT station lists over a year, then the full label
pull for 2010 to 2020, then frozen splits and the baseline ladder.

Not verified:

- Low latitudes at short range. Only 2 fitted pairs under 1,000 km have both
  stations under 30 degrees, so the short-range result is a mid-latitude one, and
  mostly European.
- The interval on L is too narrow. It resamples days but not stations, and pairs
  sharing a station are not independent.
- The fitted c + a of 1.09 exceeds 1. The model is unconstrained there, and the
  binned means, not the fitted intercept, are the evidence at short range.
- Whether the shared error is predictable from the drivers. Correlation between
  stations shows a correction could be spatially smooth, not that a network can
  learn it.
- One year only, near solar maximum.
- Station coordinates came from pynasonde's table, since GIRO returned 504.
