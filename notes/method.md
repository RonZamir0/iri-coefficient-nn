# Method

Working detail behind `brain/objective.md`. The objective is the contract; this is the
reasoning and the numbers.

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
   nearest usable station.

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
through an input. The batch dimension is time, and stations are the spatial axis
inside each example.

Trap: fitting dC at a fixed time is convex least squares, so using a network for
that would be a methodological error. The valid formulation is driver
conditioning. The least-squares fit is still useful as a diagnostic in the gate.

## The forward operator

PyIRI reconstructs a parameter as a Fourier series in UT times real spherical
harmonics in space, and the reconstruction is linear in C:

```
param(t, x) = sum_jk  C[j,k] * F_FS[t,j] * F_SH[k,t,x]
```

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
2. `F_SH` is `n_sh * n_time * n_station` float64, which is 34.6 MB at the full
   basis with 96 times and 50 stations. Truncation cuts that memory but barely
   cuts build time, which the Apex transform dominates.
3. Solar interpolation is linear between two anchors, per parameter, each
   against its own solar index.

Output head sizes, and the finest spatial feature each can represent:

| Truncation | SH modes, the head width per parameter | Finest feature |
|---|---|---|
| lmax = 8 | 81 | ~2,200 km |
| lmax = 13 | 196 | ~1,400 km |
| lmax = 29 | 900 | ~700 km |

The head has no Fourier axis (D5 in `brain/decisions.md`): at one timestamp only
the SH modes act independently. The output layer dominates the parameter count,
so shrink the head rather than the body. The truncation sweep changes the head
size several-fold, so hold everything else fixed while sweeping it.

## Architecture

| Stage | What | Trained |
|---|---|---|
| Input | F10.7 (daily and 81-day trailing mean), Kp, Dst, AE, near real time (D11) | no |
| Body | MLP, then flattened-window MLP, then dilated 1-D CNN or GRU | yes |
| Head | dC in the truncated SH basis, added after solar interpolation | yes |
| Forward operator | shipped PyIRI plus the SH basis, `requires_grad=False` | no |
| Loss | masked MSE at stations, each parameter scaled by PyIRI's error variance | no |

```python
pred = pyiri + einsum('tk,ktl->tl', net(drivers), F_SH)
```

Sequence models need dilated convolutions. Receptive field is
`1 + 2 * sum(dilations)`, so dilations 1,2,4,8,16 reach 63 hours, matched to the
storm timescale. Without dilation, five layers of kernel 3 reach only 11 hours.
State the receptive field in the writeup.

Dst already integrates history, being a ring-current index, so an
instantaneous-Dst MLP can partially infer storm phase. What it cannot infer is
whether the storm is descending or recovering. Hand-built features such as
dDst/dt, hours since the Dst minimum and accumulated AE over 24 hours are a
cheap middle rung, and if they capture most of the gain that is a more
interesting finding than a GRU winning.

## The gate in detail

Three measurements, all on roughly 20 geographically spread stations over one
year, with no network, before anything is trained:

1. Spatial decorrelation length of PyIRI's error. Correlate error at station A
   against error at station B as a function of separation. Report a family of
   curves by latitude band, local time and storm state, not one scalar.
2. Variance decomposition into a spatially coherent part and a per-station part.
   A coefficient correction can only capture the coherent part, so this bounds
   achievable skill. Know it before quoting any improvement percentage.
3. Least-squares dC(t) against drivers. Fit dC independently at each timestamp
   with `basis.design_matrix`, then plot the coefficient series against F10.7,
   Kp and Dst. Visible driver dependence means there is something to learn.

Decision rule:

| Decorrelation length | Consequence |
|---|---|
| ~3,000 km | field is smooth, basis represents it comfortably, proceed |
| ~700 km | marginal, truncation order becomes the whole story |
| ~300 km | signal is below the basis floor, so coefficient space cannot represent it |

Caveat: decorrelation can only be measured where stations exist, so applying the
number to the voids is itself an assumption. This is a partial pre-emption of
E1, not a substitute for it.

Pick the stations by geographic spread, not record count. A set chosen by data
volume collapses onto Europe and North America and says nothing about the 1,000
to 5,000 km range that decides the project.

## E1 variants

| Variant | Form | Sees location |
|---|---|---|
| A. From scratch | `NN(drivers, lat, lon, t) -> foF2` | yes |
| B. Input feature | `NN(drivers, lat, lon, t, PyIRI) -> foF2` | yes |
| C. Pointwise residual | `PyIRI + NN(drivers, lat, lon, t)` | yes |
| D. Coefficient space | `basis @ (C0 + NN(drivers))` | no |

Expect D to lose at zero distance and win far away. Local freedom helps where
there is local data; the curves cross somewhere in the void, and that crossing
is the result.

What is not uncertain: B strictly contains C in capacity, since `NN(x, p)` can
express `p + g(x)` exactly, so the ordering follows from bias-variance theory.
What is unmeasured is the magnitude, meaning whether the transfer radius is
shorter or longer than typical station spacing. Do not oversell the ablation as
a discovery.

A is the control for the whole premise. If A matches D in the void, the PyIRI
prior contributed nothing.

Watch for C and D losing outright at high solar activity, where the residual
target inherits PyIRI's `limit_Nm` clamping discontinuity. There the constraint
to stay near PyIRI is pure bias with no variance payoff, and B should win by
routing around a broken baseline.

Cite Meyer and Pebesma's Area of Applicability for the formal version of the
transfer radius rather than reinventing it.

## Evaluation detail

Baseline ladder, in order:

0. PyIRI as shipped
1. PyIRI plus a single global constant offset
2. PyIRI plus a per-station constant bias, which is the real bar
3. PyIRI plus per-station-and-local-time bias
4. IRTAM, where coefficients are available

Optionally add per-station offsets as nuisance parameters, learned during
training and discarded at prediction time. Structurally a mixed-effects model:
global fixed effect plus per-station random effect. The offsets absorb
instrument quirks so the global correction is not contorting to fit every
calibrations.

Storm metrics, since storms are a few percent of the record and pooled RMSE
averages them away:

1. Error against Kp bin, two curves. PyIRI's should climb since it has no
   mechanism to respond; ours should stay flatter.
2. Superposed epoch analysis. Align storms on the Dst minimum and plot error
   against hours from t=0. PyIRI should show a signature it cannot remove.
3. Storm-time transfer radius, which should be the best case for a global
   correction since storms are planetary-scale.

Split the storm claim in the writeup. "Geomagnetic drivers help" is expected and
cheap; Ji et al. got about 19% with instantaneous Kp and one hidden layer.
"Storm-time correction transfers to stations we never trained on" is the
contribution.

Report per-station metrics, not just pooled. Coverage is 7.6x uneven, so an
unweighted average measures a few well-instrumented mid-latitude sites.

## Status

Done: forward operator verified to 2.5e-15; truncation confirmed to be a
contiguous slice; all three data sources working with measured costs; station
inventory with spread selection and void measurement; prior art surveyed.

Next: the gate, then PyIRI baseline evaluation at stations
(4.19 s per simulated day, roughly 4.7 h for 11 years, parallel across days),
then freeze the splits, then the baseline ladder, then E1.

## Open questions

1. Quality filtering. Contamination is about 0.2% of records but severe in
   magnitude, and the CS confidence score is not recovered by the SAO parser, so
   the filter must come from physical bounds plus
   `PyVALION.robust_iterative_filter`. Does losing CS change which records
   survive?
2. Which held-out year gives the most informative solar-activity extrapolation.
3. How many SH terms the correction should span. Sweep it; truncation order is
   the regularization strength and arguably an experiment in its own right.
4. Whether the residual is dominated by the missing geomagnetic dependence or by
   the linear solar interpolation. The gate should answer this and redirect
   effort.
5. Whether the network should receive day-of-year. Monthly coefficient sets
   handle season coarsely, but equinoctial asymmetry lives inside a month. Cheap
   to ablate; decide explicitly rather than by default.
