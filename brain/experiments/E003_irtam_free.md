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

Change: pending.

Dev check lines: pending.

Decision: pending.

Not verified: pending.
