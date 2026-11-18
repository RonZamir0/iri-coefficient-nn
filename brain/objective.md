# Objective

Train a neural network that predicts a correction to PyIRI's spherical-harmonic
coefficients from space-weather drivers, then measure how far that correction
transfers away from the stations it was trained on.

```
drivers (F10.7, Kp, Dst, AE)
  -> network -> dC                 coefficient correction; no location input
  -> [frozen basis] @ dC           PyIRI's own spherical harmonics
  -> PyIRI + correction            foF2 and hmF2 at a station
  -> compared against the ionosonde
```

The network never sees an observation at prediction time, and never sees
latitude or longitude at all.

## Research question

Does forcing a learned correction into a smooth, low-dimensional, physically
structured output space make it generalize further than an unconstrained one,
and by how much? This is a neural networks project about inductive bias and
out-of-distribution generalization. The ionosphere is the testbed.

The testbed is real because PyIRI has no geomagnetic input at all, and because
assimilation can only correct the map where stations exist. The worst point on
Earth is 5,076 km from the nearest usable station.

## Approach

The correction lives in coefficient space, so it is global by construction and
cannot spike at one station and diverge 200 km away. Truncating the basis is the
regularizer. Location enters after the network, through the frozen basis, so
station geometry reaches the model through the gradient rather than through an
input.

| Decision | Choice |
|---|---|
| Model | one model for all stations; batch dimension is time |
| Targets | foF2 and hmF2 only |
| Body | MLP, then flattened-window MLP, then dilated 1-D CNN or GRU |
| Head | dC in a truncated basis: 81 per parameter at lmax 8, 196 at lmax 13 |
| Forward operator | PyIRI's own contraction, frozen, verified to 2.5e-15 |
| Loss | masked MSE at stations, each parameter scaled by PyIRI's error variance |

```python
pred = pyiri + einsum('tk,ktl->tl', net(drivers), F_SH)
```

The full basis resolves nothing finer than about 700 km. That ceiling is what
the gate measures against.

## Experiments

### The gate: can the basis represent the error at all?

Runs before anything is trained, and decides whether the rest proceeds.

Measure the spatial decorrelation length of PyIRI's error with no network, on
about 20 geographically spread stations over one year: correlate the error at
one station against the error at another as a function of the distance between
them, and find where that correlation dies. Alongside it, split the residual
variance into a spatially coherent part and a per-station part, which bounds
achievable skill, and fit dC(t) by least squares to see whether it depends
visibly on the drivers.

| Decorrelation length | Consequence |
|---|---|
| ~3,000 km | basis represents the error comfortably, proceed |
| ~700 km | marginal, truncation order becomes the whole story |
| ~300 km | signal is below the basis floor, approach refuted, report the measurement |

### E1: does the correction's form control how far it transfers?

Four forms of the same correction on identical drivers and splits. A, B and C
are the control group, not rival proposals.

| Variant | Form | Sees location |
|---|---|---|
| A. From scratch | `NN(drivers, lat, lon, t) -> foF2` | yes |
| B. Input feature | `NN(drivers, lat, lon, t, PyIRI) -> foF2` | yes |
| C. Pointwise residual | `PyIRI + NN(drivers, lat, lon, t)` | yes |
| D. Coefficient space | `PyIRI + basis @ NN(drivers)` | no |

Deliverable is the transfer radius: test error against distance to the nearest
training station under leave-station-out, and the distance where each variant
crosses PyIRI's own error. Expect D to lose near zero distance and win far away.

The ordering of B and C follows from capacity, not measurement. What is
unmeasured is the magnitude, meaning whether the radius is shorter or longer
than typical station spacing.

### E2: does the model know when it is wrong?

Make the network output an error bar alongside each prediction, either from a
second output head trained against a Gaussian likelihood or from the spread of
an ensemble of independently initialized models.

Then test whether that error bar is honest, using coverage, reliability
diagrams and CRPS. The question that matters here is narrower than overall
calibration: does predicted uncertainty grow with distance from the nearest
training station? A model that is confidently wrong over the empty Pacific is
worse than one that reports low confidence there and abstains.

### E3: how much driver history does the task need?

A storm's effect depends on how long it has been going, not just how strong it
is now, so a model fed only the current drivers cannot tell the start of a
storm from its recovery. Giving it a trailing window of drivers fixes that in
principle. The question is how long a window, and whether the architecture
reading it matters.

Four rungs, each isolating one thing:

| Model | Isolates |
|---|---|
| instantaneous drivers | do drivers help at all? |
| the window flattened into one long input vector | does history help, with no architectural prior? |
| hand-built summaries such as dDst/dt and hours since the Dst minimum | do a few specific features suffice? |
| dilated CNN or GRU over the window | does a time-aware architecture beat those? |

Deliverable is skill against window length, split storm against quiet, which
also measures how long the ionosphere remembers. Use dilated convolutions:
dilations 1,2,4,8,16 reach 63 hours, while five undilated layers of kernel 3
reach only 11, so an undilated model would silently see half a day of a
three-day window.

### E4: does the choice of units change what the model learns?

foF2 in MHz and peak electron density are the same physical quantity related by
a square law, so the units decide what a squared loss actually penalizes.
Training against density weights daytime and solar-maximum errors far more
heavily than training against frequency does; training against log density
weights them roughly evenly in relative terms.

Train the same model in all three spaces and compare. The choice is usually made
by default, and it silently decides which regime the model optimizes for.

## Evaluation

Splits are by station, by year, and by storm with gaps of at least one context
window. Never random: 5-minute data is autocorrelated and a random split invents
skill.

The headline split is leave-station-out across all usable stations (D8). The
stations IRTAM never assimilated were the first choice, because the benchmark
defines them rather than we do, but over 2015 only 8 of the 49 usable stations
are absent from every GAMBIT list, too few to carry the result. Those 8 remain
the place to compare against IRTAM, since comparing at a station it assimilated
measures nothing.

Baselines in order: PyIRI as shipped, a global constant offset, a per-station
constant bias, per-station-and-local-time bias, then IRTAM. The per-station
constant is the bar to beat on the year and storm splits. On held-out stations,
where no per-station bias can be fitted, the bar is PyIRI as shipped.

Report the transfer radius curve, never a pooled RMSE, which is dominated by
dense Europe and North America and inverts the conclusion. Report per-station
metrics alongside, since coverage is 7.6x uneven.

A storm is a Kp G1 event or larger (D14). Storm results are conditioned,
because storms are a minority of the record, about a sixth of its hours:
error against Kp bin as two curves, superposed epoch analysis aligned on the
Kp peak, and transfer radius on storm records only. Bootstrap over storms,
175 in 11 years, not over records, and fix the storm list from the Kp
threshold before looking at results.

Independent validation needs a different instrument, either Jason altimeter TEC
or Madrigal GNSS TEC. The ionosonde TEC column comes from the station's own
fitted profile and is not independent.

## Constraints

- PyIRI stays pinned at 0.1.7, unedited. It is the reference, not a fork.
- `python -m iricoeff.basis` must agree with `IRI_sh_params` to better than
  1e-10 relative, or nothing downstream is trustworthy.
- No per-station models. That is the pointwise baseline, not the method.
- Fitting dC at a fixed time is convex least squares, so it is a diagnostic and
  never the method.
- Every network input must be available in near real time, so the model can
  run as a nowcast (D11). Forecasting at a lead time is out of scope.
- A documented failure to beat the baselines is an acceptable result.

Detail lives in the top-level notes/: method.md for the reasoning and open
questions, data_sources.md for routes and measured costs, prior_art.md for
positioning, pyiri_source_map.md for file and line references into PyIRI.
