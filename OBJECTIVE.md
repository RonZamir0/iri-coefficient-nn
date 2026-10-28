# Objective

The fixed contract for this project. Agents may read this file and may not edit
it. Reasoning, measured costs and prior art live in notes/: method.md,
data_sources.md, prior_art.md, pyiri_source_map.md.

## Outcome

A neural network predicts a correction to PyIRI's spherical-harmonic
coefficients from space-weather drivers alone, and we report how far that
correction still helps away from the stations it was trained on.

## Success

Measured on stations and years held out of training, never on training data.

- Transfer radius. For each E1 variant, test error against distance to the
  nearest training station, and the distance where it crosses PyIRI's own
  error. The curve is the deliverable. A pooled RMSE is not, because it is
  dominated by dense Europe and North America and inverts the conclusion.
- foF2 RMSE on held-out stations beats PyIRI and beats a per-station constant
  bias correction. The per-station constant is the bar.
- Storm result reported separately: error against Kp bin as two curves, and
  transfer radius on storm records only.
- A documented failure to beat the baselines is an acceptable result.

## Limits that must hold

- The network receives drivers only, never latitude or longitude. Location
  enters after the network, through the frozen basis.
- The forward operator matches PyIRI's IRI_sh_params to better than 1e-10
  relative, checked by `python -m iricoeff.basis`. It is 2.5e-15 today.
- One model covers all stations. No per-station models.
- Targets are foF2 and hmF2. B0 and B1 are ARTIST fits against an assumed
  profile shape, not measurements.
- Splits are by station, by year and by storm, with gaps of at least one
  context window. Never random: 5-minute data is autocorrelated and a random
  split invents skill.
- PyIRI stays pinned at 0.1.7, unedited. It is the reference, not a fork.
- The correction is a truncated coefficient field. The full basis resolves
  nothing finer than about 700 km.
- numpy, torch and the Python standard library. No new modelling packages.

## Experiments

- E1. Four forms of the same correction, identical drivers and splits: from
  scratch, PyIRI as an input feature, pointwise residual, and coefficient
  space. The first three are the control group, not rival proposals.
- E2. Does predicted uncertainty grow with distance from training stations?
- E3. How much driver history the task needs. Ladder from instantaneous
  drivers to a dilated CNN, sweeping the context window.
- E4. Target space: MHz against density against log density.

## Evidence rules

- Development feedback comes from the 20 spread stations of the week-1 subset.
- Acceptance comes only from stations and years never trained on. The headline
  split is the stations IRTAM never assimilated, 46 of 129 at a sampled
  timestamp, because the benchmark defines it rather than we do.
- Comparing against IRTAM at a station it assimilated measures nothing.
- Confidence intervals bootstrap over storms, roughly 30 to 50 in 11 years,
  not over records.
- The storm list is fixed from Dst thresholds before any result is looked at.

## Budget and stopping

- Week 1 is a gate. Measure the spatial decorrelation length of PyIRI's error
  with no network. Below about 300 km the basis cannot represent the signal
  and the approach is refuted. Report that with the measurement that proves it.
- Order after the gate: PyIRI baselines at stations, freeze splits, baseline
  ladder, E1, E2, E3, E4.
- Stop an experiment when its target is met, when its time box ends, or after
  two consecutive runs that fail the development check.

## Out of scope

Beating IRTAM, B0 and B1 as targets, end-to-end electron density profile
supervision unless time remains, forecasting rather than nowcasting, and
packaging or release.
