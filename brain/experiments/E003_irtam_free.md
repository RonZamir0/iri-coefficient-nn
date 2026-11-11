# E003: which usable stations did IRTAM never assimilate?

Serves: the headline split in objective.md, via D8.

Hypothesis: at least 10 of the 49 usable stations are absent from every GAMBIT
foF2 and hmF2 assimilation list in 2015. At one timestamp, 2015-03-17T12:00, 12
were. Fixed before fetching:

- Sampling: GAMBIT foF2 and hmF2 responses for 2015 every 25 hours from
  2015-01-01T00:00, so the sampled UT advances one hour a day and covers every
  hour every 24 days. 351 samples per parameter.
- A station counts as assimilated if any sampled foF2 or hmF2 list holds it.
  IRTAM-free means usable and in none of them.
- Decision: 10 or more IRTAM-free stations keeps the headline split as those
  stations. Fewer than 10 triggers the D8 fallback: the main result becomes
  leave-station-out across all usable stations, and the IRTAM comparison
  becomes secondary. 10 is a judgment: enough stations for a per-station spread
  and a transfer curve with several points.
- Convergence: report the size of the assimilated union after each tenth of the
  samples. If it still grew in the last quarter, the IRTAM-free set is an upper
  bound and the record says so.

Date and model: 2026-11-11. Claude Opus 5.5. No network trained.

Starting commit: a04e889.

Change: none to the method. `scripts/e003_irtam_free.py` reads the GAMBIT
responses in `data/irtam_2015/` and writes `data/e003/summary.json`. The fetch
command's `--end 2015-12-31` stops at midnight, so the 351st sample,
2015-12-31T14:00, was fetched separately before the run. All 702 files are in.

Dev check lines:

```
samples: 702 files; foF2 351 files, stations per list min 5 median 42 max 61; hmF2 351 files, stations per list min 3 median 38 max 47
assimilated anywhere: 71 codes, 41 of 49 usable
usable assimilated after each tenth of samples: 28 28 39 39 39 40 40 40 41 41
growth in the last quarter: 1 -> IRTAM-free set is an upper bound
IRTAM-free usable stations: 8: HA419 JB57N OK426 RL052 RO041 SJJ18 TR170 WI937
DECISION: 8 vs 10 -> D8 fallback
```

Decision: 8 IRTAM-free stations against a threshold of 10, so the D8 fallback
applies. The main result is leave-station-out across all usable stations, by
the 5 folds in `splits/v1.json`. The headline station test set is empty. The
IRTAM comparison is secondary.

The single timestamp overstated the IRTAM-free set: 12 there, 8 over the year.
The union still grew by one in the last quarter, so 8 is an upper bound; a
denser sample could only lower it, which leaves the decision unchanged.

Three of the 8 have a near neighbour that IRTAM did assimilate: WI937 is 8 km
from WP937 (r 0.81 in E002), RL052 is 66 km from FF051 and SJJ18 is 100 km
from PRJ18. So even those 8
would not have been clean tests of IRTAM away from its inputs.

Not verified:

- Whether IRTAM assimilates stations at hours this 25 h sampling missed. The
  union still grew late in the year.
- Whether GAMBIT's list is the full set IRTAM used, or only those that passed
  its quality control at that time.
- Lists for years other than 2015.
