# Draft, unnumbered: latitude regime against distance in E010's transfer

Pre-registration, drafted 2026-11-22 after E010's results were seen, and
before any of its statistics is computed. Revised the same day with the user's
answers to its open questions (listed at the end). It freezes when the user
says to run. A change to anything below after that is a new experiment.

Numbering: drafted as E011. On 2026-11-30 the user ran the storm-time
driver window as E011 instead, so this draft is unnumbered. When it runs, it
takes the next free number, and its files are renamed to match.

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

Outputs: `scripts/draft_latitude_regime.py` writes `data/eNNN/per_station.csv`
(param, class, station, band, qd, d, g by seed and median, g_seen),
`data/eNNN/summary.json` and `data/eNNN/run.log`. The figure,
`brain/experiments/ENNN_latitude_regime.png` from `scripts/eNNN_figure.py`,
plots g against d coloured by band, with the mid-latitude line and its
prediction interval. The figure script is written after the run.

Cost: seconds. Before freezing, the full path was exercised once on a copy
of E010's table with random RMSEs, in scratch, to catch code errors without
producing a real result. The smoke run on the real table prints checks and
bands only.

Date and model: drafted 2026-11-22, Claude Opus 5.5. No network trained.

Starting commit: 5ab1023, with this record, the script and the updates to
`state.md` and `brain_info.md` uncommitted.

Not verified, at drafting:

- Whether quasi-dipole latitude is the right coordinate for the low band.
  The equatorial anomaly crests sit near 15 degrees magnetic, so a station
  at 13 degrees (Hainan) is near a crest while one at 0 (Jicamarca) is under
  the trough; one band treats them alike.
- Whether a straight line in d is the right trend. E010's bins were flat
  from 500 to 2,000 km and dropped beyond, which a line does not follow.
- E010 noted low gains at mid-latitude, nearby stations in southeastern
  Australia. Nothing here explains them.

## Open questions, answered by the user on 2026-11-22

1. Bands: 20 and 60 degrees, QD averaged over the test years 2014 and 2019.
   CAJ2M is mid. The E010 map used the 2015 epoch, where CAJ2M is low; the
   map is unchanged.
2. H2: kept as a hypothesis, flagged as weak.
3. More high-latitude stations: queued in `state.md` as a data task, not
   started.
4. Eastern Australia and New Zealand: a descriptive item, D, in this record.
