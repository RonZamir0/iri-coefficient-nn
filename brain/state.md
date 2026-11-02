# State

Updated 2026-11-02.

## Baseline

No baseline has been measured. There is no model, training loop or downloaded
data yet. These are the baselines from `objective.md`, in order:

| Rung | Baseline | Result |
|---|---|---|
| 0 | PyIRI as shipped | not measured |
| 1 | global constant offset | not measured |
| 2 | per-station constant bias, the bar to beat | not measured |
| 3 | per-station and local-time bias | not measured |
| 4 | IRTAM | not measured |

The forward operator check passes on 2026-11-02: foF2 2.49e-15, hmF2 3.06e-15,
worst of six parameters 4.49e-15 on B1, against a limit of 1e-10. All 8 tests
pass.

## Next action

E001, the gate from `objective.md`. With no network, measure the decorrelation
length of PyIRI's error on 20 spread stations over one year, split the residual
variance, and fit dC(t) by least squares. The decorrelation table in
`objective.md` decides whether the rest proceeds. Labels and drivers must be
fetched first. Questions 1 and 2 below need an answer inside E001.

## Open questions

1. What should the gate's least-squares fit solve? At one timestamp with the 20
   spread stations, the design matrix has rank 16 at lmax 3 and rank 20 from
   lmax 4 up, against 176, 275 and 891 columns at lmax 3, 4 and 8. A fit at lmax
   8 needs a stronger constraint, a window, or a lower truncation.
2. Which forward model counts as PyIRI? `op.predict` equals `IRI_density_1day`
   only on day 15, because the shipped model blends two months on other days. On
   days 3 and 28 of March 2015 at the 20 stations, the gap reached 1.37 MHz in
   foF2, with a mean of 0.19 to 0.38 MHz, and 54 km in hmF2.
3. Is dC applied at the two solar anchors or after solar interpolation? The 891
   head width in `objective.md` covers one parameter with no solar axis. Two
   targets need 1,782 outputs, or 3,564 with both anchors.
4. Should the head keep the Fourier axis? At one timestamp and lmax 8, only 81
   of the 891 outputs act independently, measured as rank 81 at 400 points.
5. How is hmF2 weighted in the loss? `objective.md` gives the loss in MHz, but
   hmF2 is in km.
6. What is the bar to beat under leave-station-out? A per-station constant bias
   cannot be fitted at a held-out station.
7. Is the headline split large enough? At 2015-03-17T12:00, 12 of the 48 usable
   stations are in neither GAMBIT list, and requiring never assimilated over a
   longer period can only lower that.
8. Where can coordinates for the 45 unplaced stations come from? GIRO's list was
   reachable on 2026-11-02 and the inventory still gave 91 located, 45 unplaced
   and 48 usable, so re-running it will not help.
9. Is E5 dropped? `notes/data_sources.md` and `notes/pyiri_source_map.md`
   mention it, but `objective.md` stops at E4.
10. What does the literature still change? The Vesnin 2014 thesis has a section
    on the spatial limit of assimilative maps, which bears on the gate, but its
    host refused the connection. A 2020 JASTP paper, "Improving the ionospheric
    model accuracy using artificial neural network", is reported in search
    results to map IRI spherical-harmonic coefficients to GIM coefficients. Its
    full text returned 403. A summary pass over the 2026 deep learning review
    found no work on transfer to held-out stations.

Open questions 1 to 5 in `notes/method.md` also stand.

## Known errors, not yet fixed

- `fetch_irtam.parse` and `sources.stations` drop station codes containing an
  underscore. At 2015-03-17T12:00, `NI63_` is assimilated for foF2, and the
  parser returns 59 of 60. Fix this before freezing the headline split, or an
  assimilated station lands in the held-out set.
- `notes/data_sources.md` says 46 of 129 stations were assimilated. The foF2
  list has 60 and the hmF2 list has 46, and 129 is undercounted by the same
  regex.
- `F_SH` at the full basis with 96 times and 50 stations is 34.6 MB, not the 345
  MB stated in `CLAUDE.md`, `notes/method.md` and `basis.py`. `basis.build` also
  computes the full basis before slicing, so truncating does not lower its cost.
- The contraction is at `sh_library.py:167`, not `:163` as `basis.py` and
  `notes/pyiri_source_map.md` say.
- `notes/method.md`, `notes/prior_art.md`, `notes/pyiri_source_map.md` and
  `stations.py` still call the gate week 1.
