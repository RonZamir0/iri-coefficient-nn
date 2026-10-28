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

## Framing

This is a neural networks project. The question is about inductive bias and
out-of-distribution generalization: does forcing a learned correction into a
smooth, low-dimensional, physically structured output space make it generalize
further than an unconstrained one? The ionosphere is the testbed, not the point.

Two properties of the baseline make the testbed real:

1. PyIRI has no geomagnetic input. Verified from the signature
   `IRI_density_1day(year, month, day, aUT, alon, alat, aalt, F107)`. A severe
   storm and a quiet day at the same F10.7 return identical answers.
2. Assimilation cannot reach data voids. IRTAM ingests live station data, so it
   only helps where stations are. The worst point on Earth is 5,076 km from the
   nearest usable station. A driver-conditioned correction could in principle
   help there.

Scoping: the claim is not that this beats IRTAM. It is that assimilation is
structurally blind in data voids, and we measure whether a learned global
correction is not. The best framing is that this produces a better background
field for assimilation, additive rather than competing.

## Why the coefficient form

A low-order coefficient correction is global by construction. It cannot produce
a spiky local fit to one station that diverges 200 km away. Truncating the basis
*is* the regularizer: a structural constraint, not a loss penalty.

Location enters after the network, through the frozen basis matrix. The gradient
from each station's error flows back through the basis functions evaluated at
that station, so station geometry shapes learning through the loss rather than
through an input. One model covers all stations. The batch dimension is time,
and stations are the spatial axis inside each example. Never train per-station
models; that is the pointwise baseline this project tests against.

Trap to avoid: fitting dC at a fixed time is convex least squares, so using a
network for that would be a methodological error. The valid formulation is
driver conditioning. The least-squares fit is still useful as a week-1
diagnostic, but not as the method.

## The forward operator

PyIRI reconstructs a parameter as a Fourier series in UT times real spherical
harmonics in space, and the reconstruction is linear in C:

```
param(t, x) = sum_jk  C[j,k] * F_FS[t,j] * F_SH[k,t,x]
```

`iricoeff.basis` rebuilds this and reproduces `IRI_sh_params` to 2.5e-15 on all
six parameters. Run `python -m iricoeff.basis` after any change here or any
PyIRI upgrade. If it fails, nothing downstream is trustworthy.

| Fact | Value |
|---|---|
| Coefficient array | `(6 params, 2 solar anchors, 11 Fourier, 900 SH)` |
| Spherical harmonics | real, 4pi-normalised, lmax = 29 |
| Mode index | `l*(l+1) + m`, so degree l occupies `[l^2, (l+1)^2)` |
| Truncation | a contiguous slice, `F_SH[:(L+1)^2]` |
| Solar anchors | foF2 and hmF2 on IG12 0-100; B0, B1, M3000F2, foEs on R12 0-100 |

Three things that are easy to get wrong:

1. The basis is not geographic. Spherical harmonics are evaluated in
   quasi-dipole colatitude and magnetic local time, so station coordinates need
   the Apex transform, and `F_SH` carries a time axis. There is no single fixed
   matrix per station.
2. `F_SH` is `n_sh * n_time * n_station` float64, which reaches 345 MB at the
   full basis with 96 times and 50 stations. Truncate before building.
3. Solar interpolation is linear between two anchors, per parameter, each
   against its own solar index.

Output head sizes, and the finest spatial feature each can represent:

| Truncation | SH modes | Head width | Finest feature |
|---|---|---|---|
| lmax = 8 | 81 | 891 | ~2,200 km |
| lmax = 13 | 196 | 2,156 | ~1,400 km |
| lmax = 29 | 900 | 9,900 | ~700 km |

The output layer dominates the parameter count, so shrink the head rather than
the body.

## Architecture

| Stage | What | Trained |
|---|---|---|
| Input | F10.7 (daily and 81-day mean), Kp, Dst, AE | no |
| Body | MLP, then flattened-window MLP, then dilated 1-D CNN or GRU | yes |
| Head | dC in the truncated SH x Fourier basis | yes |
| Forward operator | PyIRI's contraction, `requires_grad=False` | no |
| Loss | masked MSE in MHz at stations | no |

```python
pred = einsum('ij,jk,kil->il', F_FS, C0 + net(drivers), F_SH)
```

Target parameters are foF2 and hmF2 only. B0 and B1 are fitted by ARTIST
against an assumed IRI-shaped profile, so training on them means partly
learning ARTIST's conventions rather than physics.

Sequence models need dilated convolutions. Receptive field is
`1 + 2 * sum(dilations)`, so dilations 1,2,4,8,16 reach 63 hours, matched to the
storm timescale. Without dilation, five layers of kernel 3 reach only 11 hours.

## Experiments

### Week 1, the decision gate

Measure the spatial decorrelation length of PyIRI's error with no network at
all, from roughly 20 geographically spread stations over one year. Also
decompose the residual variance into a spatially coherent part and a
per-station part, which bounds achievable skill, and fit dC(t) by least squares
to check whether it has visible driver dependence.

This can falsify the primary approach, because the basis cannot represent
features finer than about 700 km:

| Decorrelation length | Consequence |
|---|---|
| ~3,000 km | field is smooth, basis represents it comfortably, proceed |
| ~700 km | marginal, truncation order becomes the whole story |
| ~300 km | signal is below the basis floor, so coefficient space cannot represent it. Report the negative result with the measurement that proves it. |

Caveat: decorrelation can only be measured where stations exist, so applying
the number to the voids is itself an assumption.

### E1, how the correction's representation controls transfer

Four forms of the same correction, identical drivers and splits. A, B and C are
the control group; D is the project.

| Variant | Form | Sees location |
|---|---|---|
| A. From scratch | `NN(drivers, lat, lon, t) -> foF2` | yes |
| B. Input feature | `NN(drivers, lat, lon, t, PyIRI) -> foF2` | yes |
| C. Pointwise residual | `PyIRI + NN(drivers, lat, lon, t)` | yes |
| D. Coefficient space | `basis @ (C0 + NN(drivers))` | no |

Deliverable is the transfer radius: test error against distance to the nearest
training station under leave-station-out, with the crossing of PyIRI's own error
reported per variant. Expect D to lose at zero distance and win far away.
Report the curve, never a pooled RMSE, which is dominated by dense Europe and
North America and would invert the conclusion.

What is not uncertain: B strictly contains C in capacity, so the ordering
follows from bias-variance theory. What is unmeasured is the magnitude, meaning
whether the transfer radius is shorter or longer than typical station spacing.

### E2, calibration

Heteroscedastic head, Gaussian NLL, deep ensemble. The question that matters is
whether predicted uncertainty grows with distance from the nearest training
station.

### E3, temporal context

Ladder: PyIRI, then instantaneous-driver MLP, then flattened-window MLP, then
hand-built temporal features, then dilated CNN or GRU. Each rung isolates one
thing, and the flattened window is the rung people skip. Sweep the context
window and plot skill against length; the saturation point measures the
ionosphere's memory.

### E4, target space

foF2 in MHz versus NmF2 density versus log density. One afternoon.

### E5, stretch

Port the profile builder to torch for end-to-end supervision. Gradient
singularity at the F2 peak; see `notes/pyiri_source_map.md`.

## Evaluation

Never split randomly. Five-minute data is heavily autocorrelated, and a random
split is the most likely way to produce a wrong but impressive number. Split by
year, by station with spatial blocking, and by storm with gaps of at least one
context window.

The headline split is leave-out-what-IRTAM-never-saw. Each GAMBIT file lists the
stations IRTAM assimilated at that timestamp, only 46 of 129 at one sampled
time, so the rest form a held-out set defined by the benchmark rather than by
us. Comparing to IRTAM at an assimilated station measures nothing about
transfer.

Baseline ladder: PyIRI as shipped, then a global constant offset, then a
per-station constant bias, then per-station-and-local-time bias, then IRTAM.
The per-station constant is the real bar to beat.

Storm metrics need conditioning, because storms are a few percent of the record
and pooled RMSE averages them away. Report error against Kp bin as two curves,
superposed epoch analysis aligned on the Dst minimum, and storm-time transfer
radius. Sample size is storms, roughly 30 to 50 in 11 years, not records, so
bootstrap over storms and pre-register the storm list.

Split the storm claim in the writeup. "Geomagnetic drivers help" is expected and
cheap; Ji et al. (2026) got about 19% with instantaneous Kp and one hidden
layer. "Storm-time correction transfers to stations we never trained on" is the
contribution.

Independent validation needs a genuinely different instrument, either Jason
altimeter TEC or Madrigal GNSS TEC. The ionosonde TEC column is not independent,
since it comes from the station's own fitted profile.

## Status

Done: forward operator verified to 2.5e-15; truncation confirmed to be a
contiguous slice; all three data sources working with measured costs; station
inventory with spread selection and void measurement; prior art surveyed.

Next: the week-1 measurement, then PyIRI baseline evaluation at stations
(4.19 s per simulated day, roughly 4.7 h for 11 years, parallel across days),
then freeze the splits, then the baseline ladder, then E1.

Open questions:

1. Quality filtering. Contamination is about 0.2% of records but severe in
   magnitude, and the CS confidence score is not recovered by the SAO parser,
   so the filter must come from physical bounds plus
   `PyVALION.robust_iterative_filter`.
2. Which held-out year gives the most informative solar-activity extrapolation.
3. How many SH terms the correction should span. Sweep it; truncation order is
   the regularization strength.
4. Whether the residual is dominated by the missing geomagnetic dependence or
   by the linear solar interpolation. Week 1 should answer this and redirect
   effort.
5. Whether the network should receive day-of-year. Monthly coefficient sets
   handle season coarsely, but equinoctial asymmetry lives inside a month.

See `notes/data_sources.md` for data routes, measured timings and data hygiene
traps, `notes/prior_art.md` for positioning, and `notes/pyiri_source_map.md`
for file and line references into PyIRI 0.1.7.
