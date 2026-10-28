# Objective

Train a neural network that predicts a correction to PyIRI's spherical-harmonic
coefficients from space-weather drivers, then measure how far that correction
transfers away from the stations it was trained on.

```
drivers (F10.7, Kp, Dst, AE)
  -> network -> dC                 coefficient correction; no location input
  -> C0 + dC                       added to PyIRI's frozen coefficients
  -> [frozen basis contraction]    PyIRI's own linear operator
  -> foF2 at a station, in MHz     compared against the ionosonde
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
| Head | dC in a truncated basis: 891 wide at lmax 8, 2,156 at lmax 13 |
| Forward operator | PyIRI's own contraction, frozen, verified to 2.5e-15 |
| Loss | masked MSE in MHz at station locations |

```python
pred = einsum('ij,jk,kil->il', F_FS, C0 + net(drivers), F_SH)
```

The full basis resolves nothing finer than about 700 km. That ceiling is what
week 1 tests against.

## Experiments

### Week 1: the gate

Measure the spatial decorrelation length of PyIRI's error with no network, on
about 20 geographically spread stations over one year. Also decompose the
residual variance into coherent and per-station parts, which bounds achievable
skill, and fit dC(t) by least squares to see whether it depends visibly on the
drivers.

Outcome decides whether the rest proceeds:

| Decorrelation length | Consequence |
|---|---|
| ~3,000 km | basis represents the error comfortably, proceed |
| ~700 km | marginal, truncation order becomes the whole story |
| ~300 km | signal is below the basis floor, approach refuted, report the measurement |

### E1: how the correction's representation controls transfer

Four forms of the same correction on identical drivers and splits. A, B and C
are the control group, not rival proposals.

| Variant | Form | Sees location |
|---|---|---|
| A. From scratch | `NN(drivers, lat, lon, t) -> foF2` | yes |
| B. Input feature | `NN(drivers, lat, lon, t, PyIRI) -> foF2` | yes |
| C. Pointwise residual | `PyIRI + NN(drivers, lat, lon, t)` | yes |
| D. Coefficient space | `basis @ (C0 + NN(drivers))` | no |

Deliverable is the transfer radius: test error against distance to the nearest
training station under leave-station-out, and the distance where each variant
crosses PyIRI's own error. Expect D to lose near zero distance and win far away.

The ordering of B and C follows from capacity, not measurement. What is
unmeasured is the magnitude, meaning whether the radius is shorter or longer
than typical station spacing.

### E2: calibration

Heteroscedastic head, Gaussian NLL, deep ensemble. Deliverable is whether
predicted uncertainty grows with distance from the nearest training station.

### E3: temporal context

Ladder from instantaneous drivers, through a flattened window and hand-built
temporal features, to a dilated CNN or GRU. Deliverable is skill against context
window length, split storm against quiet. Dilations 1,2,4,8,16 reach 63 hours;
without dilation five layers of kernel 3 reach only 11.

### E4: target space

foF2 in MHz against density against log density. One afternoon.

## Evaluation

Splits are by station, by year, and by storm with gaps of at least one context
window. Never random: 5-minute data is autocorrelated and a random split invents
skill.

The headline split is the stations IRTAM never assimilated, 46 of 129 at a
sampled timestamp, because the benchmark defines it rather than we do. Comparing
against IRTAM at a station it assimilated measures nothing.

Baselines in order: PyIRI as shipped, a global constant offset, a per-station
constant bias, per-station-and-local-time bias, then IRTAM. The per-station
constant is the bar to beat.

Report the transfer radius curve, never a pooled RMSE, which is dominated by
dense Europe and North America and inverts the conclusion. Report per-station
metrics alongside, since coverage is 7.6x uneven.

Storm results are conditioned, because storms are a few percent of the record:
error against Kp bin as two curves, superposed epoch analysis aligned on the Dst
minimum, and transfer radius on storm records only. Bootstrap over storms,
roughly 30 to 50 in 11 years, not over records, and fix the storm list from Dst
thresholds before looking at results.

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
- A documented failure to beat the baselines is an acceptable result.

## Status

Done: forward operator verified; truncation confirmed to be a contiguous slice;
all three data sources working with measured costs; station inventory with
spread selection and void measurement; prior art surveyed.

Next: week 1, then PyIRI baselines at stations (4.19 s per simulated day,
roughly 4.7 h for 11 years, parallel across days), then freeze splits, then the
baseline ladder, then E1.

Detail lives in notes/: method.md for the reasoning and open questions,
data_sources.md for routes and measured costs, prior_art.md for positioning,
pyiri_source_map.md for file and line references into PyIRI.
