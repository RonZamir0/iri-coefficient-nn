# Decisions

Each entry gives the decision, its evidence and its scope. Reopen one only with
new evidence.

## D0: speed is not a contribution of this project

Result: much of PyIRI's runtime is repeated basis and coordinate work rather
than inherent model cost.

Decision: do not claim speed as a contribution. The contribution is spatial
transfer. Build on a cached forward operator rather than calling PyIRI per
record.

Evidence: measured 2026-11-02 with cProfile on `IRI_density_1day` for 2015-03-17
at F10.7 = 120.

- Global run, 2,701 points by 24 times by 182 altitudes: 13.1 s unprofiled, 13.9
  s profiled. `real_SH_func` takes 5.95 s, `EDP_builder_continuous` 4.35 s, the
  contraction 3.10 s and `Apex` 2.70 s. These overlap, since about 2.3 s of
  `real_SH_func` runs inside `Apex`.
- In the same run, 23,106 scipy special function calls take 3.77 s and 46,212
  `factorial` calls take 0.65 s, together 32% of the profiled total.
- Station run, 80 stations by 96 times by 1 altitude: 4.23 s unprofiled. Under
  cProfile, which inflates Python-heavy code, `Apex` takes 5.97 s of 6.87 s. It
  is called 192 times, twice per time step. The same run at 129 stations takes
  5.26 s.
- `basis.build` at 80 stations by 96 times at lmax 29 takes 1.97 s, and each
  `evaluate` takes 8 ms. The operator depends on the month and UT grid, not the
  day.

The first profile is in `../IRIsurrogate/PLAN.md`, section 11, a file git
ignores in that repository. The re-measurement reproduces its 46,212 calls and
is close on its other times, except the profile builder at 4.35 s against 3.5 s.
Its 4.19 s per day matches 80 stations, as section 11 says, and not 129, as
section 8 says.

Scope: one day, one F10.7 value and random station positions, on one arm64 Mac
with Python 3.13, numpy 2.2.6 and PyIRI 0.1.7. The 8 ms covers two parameters at
both solar anchors, with no solar interpolation or profile builder, so it is not
like-for-like with `IRI_density_1day`. Nobody has removed the repeated work, so
the achievable speedup is inferred. This says nothing about accuracy or
transfer. The profiling script was not committed.
