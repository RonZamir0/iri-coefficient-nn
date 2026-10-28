# Objective

Train a neural network that predicts a **correction to PyIRI's spherical-harmonic
coefficients from space-weather drivers**, then measure how far that correction
transfers away from the stations it was trained on.

```
drivers (F10.7, Kp, Dst, AE)
  → network → ΔC                      coefficient correction, no location input
  → C₀ + ΔC                           added to PyIRI's frozen coefficients
  → [frozen basis contraction]         PyIRI's own linear operator
  → foF2 at a station, in MHz          compared against the ionosonde
```

The network never sees an observation at prediction time, and never sees
latitude or longitude at all. It is given drivers, and it outputs a correction
to a global field.

---

## 1. Why this is worth doing

**Course framing.** This is a neural networks project. The question is about
**inductive bias and out-of-distribution generalization**: does forcing a
learned correction into a smooth, low-dimensional, physically structured output
space make it generalize further than an unconstrained one? The ionosphere is
the testbed, not the point. Keep that ordering in any writeup.

**Two gaps in the existing model make the testbed real:**

1. **PyIRI has no geomagnetic input.** Verified from the signature:
   `IRI_density_1day(year, month, day, aUT, alon, alat, aalt, F107)`. No Kp, no
   Dst, no AE. A severe storm and a quiet day at the same F10.7 return
   byte-identical answers.
2. **Assimilation cannot reach data voids.** The existing corrective system
   (IRTAM) ingests live station data, so it can only help where stations are.
   Measured: the worst point on Earth is **5,076 km from the nearest usable
   station** (South Pacific, near 36°S 120°W). A driver-conditioned correction
   could in principle help there. Whether it does is the measurement.

**The honest scoping.** We are not claiming to beat IRTAM. The claim is that
assimilation is structurally blind in data voids, and we are measuring whether a
learned global correction is not. The strongest available framing is that this
produces a better *background field* for assimilation — additive, not
competing.

---

## 2. Why the coefficient form matters

A low-order coefficient correction is **global by construction**. It physically
cannot produce a spiky local fit to one station that diverges 200 km away.
Truncating the basis *is* the regularizer — a structural constraint, not a loss
penalty.

The network receives no latitude or longitude, so it has no way even to
*represent* "this one station in Germany reads high" — precisely the failure
mode a pointwise correction model, fitted on clustered stations, is most prone
to.

Location enters **after** the network, through the frozen basis matrix. The
gradient from each station's error flows back through the basis functions
evaluated at that station, so station geometry shapes learning through the loss
rather than through an input. One model, all stations — the batch dimension is
*time*, and stations are the spatial axis inside each example. **Never train
per-station models**; that is the pointwise baseline this project exists to
test against.

### The trap to avoid

Fitting ΔC to station data *at a fixed time* is convex least squares. Using a
network for that would be a methodological error, and a reviewer will say so.
The valid formulation is **driver conditioning**: the network maps drivers to
coefficients, which is a nonlinear regression no linear solver gives you.

The least-squares fit is still useful — as a **diagnostic** (§5, week 1), not as
the method.

---

## 3. The forward operator (verified)

PyIRI reconstructs a parameter as a Fourier series in UT times real spherical
harmonics in space, and the reconstruction is **linear in C**:

```
param(t, x) = Σ_jk  C[j,k] · F_FS[t,j] · F_SH[k,t,x]
```

`iricoeff.basis` rebuilds this and **reproduces `IRI_sh_params` to 2.5e-15
relative error on all six parameters.** Run `python -m iricoeff.basis` after any
change here or any PyIRI upgrade; if it fails, nothing downstream is
trustworthy.

| Fact | Value |
|---|---|
| Coefficient array | `(6 params, 2 solar anchors, 11 Fourier, 900 SH)` |
| Spherical harmonics | real, 4π-normalised, **lmax = 29** (900 = 30²) |
| Mode index | `l*(l+1) + m` → degree *l* occupies `[l², (l+1)²)` |
| Truncation | a contiguous slice: `F_SH[:(L+1)²]` |
| Parameter order | `foF2, B0, B1, M3000F2, foEs, hmF2` |
| Solar anchors | foF2 & hmF2/SHU2015 on **IG12** 0–100; B0, B1, M3000F2, foEs on **R12** 0–100 |

### Three things that are easy to get wrong

1. **The basis is not geographic.** Spherical harmonics are evaluated in
   quasi-dipole colatitude and **magnetic local time** (`sh_library.py:160-162`),
   not lat/lon/UT. Station coordinates must go through the Apex transform, and
   because MLT advances with UT, **`F_SH` carries a time axis** — PyIRI's GEO
   contraction indexes it `kil`, not `kl`. There is no single fixed matrix per
   station.
2. **Memory.** `F_SH` is `n_sh × n_time × n_station` float64. At the full basis
   with 96 times and 50 stations that is already 345 MB. Truncate before
   building, or build in time chunks. A station's quasi-dipole latitude is
   near-constant over a year while MLT just cycles daily, so caching per station
   on a 1-minute MLT grid (~670 MB float32 for 129 stations) and indexing in is
   the optimization if it becomes a bottleneck.
3. **Solar interpolation is per-parameter.** PyIRI interpolates *linearly*
   between two anchors, each against its own solar index. It cannot be one
   matrix multiply.

### Output head sizes

| Truncation | SH modes | × 11 Fourier | Finest feature |
|---|---|---|---|
| lmax = 4 | 25 | 275 | ~4,000 km |
| **lmax = 8** | 81 | **891** | ~2,200 km |
| **lmax = 13** | 196 | **2,156** | ~1,400 km |
| lmax = 29 | 900 | 9,900 | **~700 km** |

**The output layer dominates the parameter count** (256→891 is 228k weights;
the conv stack is ~50k). Shrink the head, not the body. And note the truncation
sweep changes parameter count by 5×, so hold everything else fixed while
sweeping it.

---

## 4. Architecture

| Stage | What | Trained |
|---|---|---|
| Input | F10.7 (daily + 81-day mean), Kp, Dst, AE — 5 scalars | — |
| Body | MLP → flattened-window MLP → dilated 1-D CNN / GRU | ✅ |
| Head | ΔC in truncated SH × Fourier basis | ✅ |
| Forward operator | PyIRI's own contraction, `requires_grad=False` | ❌ |
| Loss | masked MSE in MHz at stations (Gaussian NLL for E2) | — |

```python
pred = einsum('ij,jk,kil->il', F_FS, C0 + net(drivers), F_SH)
loss = masked_mse(pred, measured_foF2)
```

**Target parameters: foF2 and hmF2 only.** B0/B1 are *fitted* by ARTIST against
an assumed IRI-shaped profile, so training against them means partly learning
ARTIST's conventions rather than physics — a weak ground truth for a project
claiming to improve on IRI. foF2 is near-direct (a critical frequency); hmF2 is
derived but standard. This also matches what IRTAM and the literature benchmark
on.

### Sequence model — receptive field is the trap

Storm response depends on **phase**, not instantaneous state: the depletion
arrives a day or more after onset, so the same Dst value means opposite things
at different points in a storm. That needs history.

Use **dilated** convolutions. Receptive field = `1 + 2·Σ dilations`:

- dilations 1,2,4,8,16 → **63 h** (≈2.6 days, matched to storm timescale)
- add 32 → 127 h
- **without dilation, five layers of kernel 3 reach only 11 h** — you would have
  built a 72-hour model that sees half a day, with nothing to warn you

State the receptive field explicitly in the writeup.

Note a subtlety: Dst already integrates history (it is a ring-current index), so
an instantaneous-Dst MLP can partially infer phase. What it cannot infer is
whether the storm is descending or recovering. A cheap middle rung — hand-built
features (`dDst/dt`, hours since Dst minimum, accumulated AE over 24 h) fed to
the plain MLP — may capture most of the gain, which would be a *more*
interesting finding than "the GRU won."

---

## 5. Experiments

### Week 1 — the decision gate. Do this before building anything.

Measure the **spatial decorrelation length of PyIRI's error** with no network at
all: compute PyIRI's error at ~20 spread stations over one year, then correlate
error-at-A against error-at-B as a function of separation.

**This can falsify the primary approach.** The basis caps at lmax=29 ≈ 700 km:

| Decorrelation length | Verdict |
|---|---|
| ~3,000 km | field is smooth, basis represents it comfortably, proceed |
| ~700 km | marginal; truncation order becomes the whole story |
| ~300 km | **signal lives below the basis floor — coefficient-space cannot represent it.** Not a tuning problem. Report it with the measurement that proves it. |

Report it as a family of curves (by latitude band, local time, storm/quiet), not
one scalar. And be honest about the limit: **you can only measure decorrelation
where stations exist**, so extrapolating the number into the voids the project
is about is itself an assumption. This is a partial pre-emption of E1, not a
substitute.

Two additions that tie week 1 directly to the architecture:

1. **Coherent vs. station-idiosyncratic variance.** Split the residual variance
   into a smooth global component and a per-station offset. A coefficient
   correction can only capture the coherent part, so that ratio is the **ceiling
   on achievable skill** — know it before quoting any improvement percentage.
2. **Least-squares ΔC(t) vs. drivers.** Fit ΔC independently at each timestamp
   by least squares (`basis.design_matrix` gives the matrix), then plot those
   coefficient series against F10.7, Kp, Dst. This is a direct preview of the
   hypernetwork's target: visible driver dependence means there is something to
   learn; noise means the conditioning has no signal.

Pick the 20 stations by **geographic spread, not record count**
(`stations.spread`) — a set chosen by data volume collapses onto Europe and
North America and tells you nothing about the 1,000–5,000 km range that decides
the project.

### E1 — how does the correction's representation control transfer?

Four forms of the same correction, identical drivers and splits:

| Variant | Form | Network sees location? |
|---|---|---|
| A. From scratch | `NN(drivers, lat, lon, t) → foF2` | yes |
| B. Input-feature | `NN(drivers, lat, lon, t, PyIRI) → foF2` | yes |
| C. Pointwise residual | `PyIRI + NN(drivers, lat, lon, t)` | yes |
| **D. Coefficient-space** | `basis @ (C₀ + NN(drivers))` | **no** |

**A, B and C are the control group, not rival proposals. D is the project.**

**Deliverable — the transfer radius.** For each variant, plot test error against
*distance to the nearest training station* under leave-station-out. The distance
where the curve crosses PyIRI's own error is that variant's transfer radius.
Cite Meyer & Pebesma's Area of Applicability for the formal version rather than
reinventing it.

**Expect D to lose at zero distance and win far away.** Local freedom helps
where you have local data. The curves cross somewhere in the void; that crossing
is the result.

> **Report the curve, never a pooled RMSE.** Pooling is dominated by dense
> Europe and North America, which is exactly where local freedom wins. You would
> conclude C beats D and have measured nothing.

**What is and is not uncertain.** B strictly contains C in capacity — `NN(x,p)`
can express `p + g(x)` exactly — so the *ordering* is bias-variance theory, not
an open question. What is unmeasured is the **magnitude**: whether the transfer
radius is shorter or longer than typical station spacing. Say so plainly; do not
oversell the ablation as a discovery.

**Watch for:** C and D may lose outright at high solar activity, where the
residual target inherits PyIRI's `limit_Nm` clamping discontinuity
(`main_library.py:3420`). There "stay near PyIRI" is pure bias with no variance
payoff, and B should win by routing around a broken baseline. That would be a
clean demonstration that a physics prior is only as good as the physics.

**A is the control for the whole premise:** if A matches D in the void, the
PyIRI prior contributed nothing.

### E2 — does the model know when it is wrong?

Heteroscedastic head, Gaussian NLL, deep ensemble. Reliability diagrams, PIT,
CRPS, coverage. **The question that matters: does predicted uncertainty grow
with distance from the nearest training station?** A model that is confidently
wrong over the Pacific is worse than one that abstains.

### E3 — how much temporal context does the task need?

Ladder, each rung isolating one thing:

| Model | Isolates |
|---|---|
| PyIRI | no geomagnetic input at all |
| MLP, instantaneous drivers | do drivers help? |
| MLP, flattened window | does history help, with no architectural prior? |
| MLP + hand-built temporal features | do a few summaries suffice? |
| dilated CNN / GRU | does a temporal architecture beat those? |

Row 3 is the one people skip; without it you cannot separate "history helped"
from "the architecture helped." Sweep the window — 0, 3, 6, 12, 24, 48, 72, 120
hours — and plot skill against context. **Where it saturates is a measurement of
the ionosphere's memory**, falling out of an ordinary hyperparameter sweep.
Split storm vs. quiet: quiet should saturate almost immediately, storms should
keep improving for days.

### E4 — does target space change what the model learns?

foF2 (MHz) vs. NmF2 (density) vs. log density. `freq2den` is at
`main_library.py:1920`. One afternoon; the squared loss weights errors
differently in each space.

### E5 — stretch, only if time remains

Port the profile builder to torch for end-to-end EDP supervision. **Gradient
hazard:** `Ramakrishnan_Rawer_function` (`sh_library.py:2104`) computes
`NmF2 * exp(-(sign(x) * |x|**B1)) / cosh(x)` with `x = (hmF2 - h) / B0`. The
gradient w.r.t. `B1` involves `log|x|`, which diverges at the F2 peak where
`x → 0`. Clamp `|x|` to an epsilon. `logistic_curve` (`edp_update.py:912`) and
`drop_up`/`drop_down` are plain sigmoids and differentiate fine.

---

## 6. Evaluation protocol

### Splits — never random

15-minute data is heavily autocorrelated; a random split puts 14:00 and 14:15 in
train and test and produces a flattering, meaningless number. **This is the
single most likely way to generate a wrong-but-impressive result.**

- **Leave-year-out** — train on e.g. 2010–2019, test a held-out year at a
  different solar activity level. Tests extrapolation in the dominant input.
- **Leave-station-out** with spatial block cross-validation. Tests spatial
  transfer, the primary measurement.
- **Leave-out-what-IRTAM-never-saw** — each GAMBIT file lists the stations IRTAM
  assimilated at that timestamp (only **46 of 129** at `2015.03.17T12:00`).
  Those non-assimilated stations are a held-out set **defined by the benchmark
  itself rather than chosen by us**, which removes the objection that we picked a
  flattering split. Use this as the headline. Note that comparing to IRTAM *at*
  an assimilated station measures nothing about transfer — it was fitted there.
- **Leave-storm-out** for the storm claims, with gaps of at least one context
  window between blocks, or sequence models leak across the boundary.

### Baseline ladder

0. PyIRI as shipped
1. PyIRI + a single global constant offset
2. **PyIRI + a per-station constant bias** ← the real bar to beat
3. PyIRI + per-station-and-local-time bias
4. IRTAM, where coefficients are available

If a per-station constant matches your model, the global correction added
nothing. Report baseline 2's number early; it is the honest bar.

Optionally add per-station offsets as **nuisance parameters** — learned during
training, discarded at prediction time. Structurally a mixed-effects model:
global fixed effect plus per-station random effect. The offsets absorb
instrument quirks so the global correction is not contorting to fit 129
calibrations.

### Storm-specific metrics

Pooled RMSE will not show the storm result — storms are a few percent of 11
years and get averaged away. Condition on activity:

1. **Error vs. Kp bin**, two curves. PyIRI's should climb (no mechanism to
   respond); yours should stay flatter. Quote the contrast: *"8% better overall,
   24% better at Kp ≥ 5."*
2. **Superposed epoch analysis** — align storms on their Dst minimum, plot error
   against hours from t=0, for PyIRI and for each model. This visualizes "the
   model knows which phase it is in" better than any table.
3. **Storm-time transfer radius** — the main metric computed on storm records
   only. This should be the best case for a global correction: storms are
   planetary-scale, so the disturbance and the correction are the same *shape*.

> **Your sample size is storms, not records.** Eleven years holds perhaps 30–50
> significant storms, and every 5-minute record inside one is massively
> autocorrelated. Bootstrap over **storms**, or the confidence intervals are
> fiction. Pre-register the storm list from Dst thresholds before looking at
> results.

**Split the storm claim in the writeup:** "geomagnetic drivers help" is expected
and cheap (Ji et al. got ~19% with instantaneous Kp and one hidden layer);
"storm-time correction transfers to stations we never trained on" is the actual
contribution.

### Other metrics

- Paired significance tests, with a block bootstrap over time blocks or stations
- **Per-station metrics, not just pooled** — coverage is 7.6× uneven (BC840
  returns 76,725 records for 2015; JI91J returns 10,085), so any unweighted
  average is really a measurement of a few well-instrumented mid-latitude sites
- Independent validation on a genuinely different instrument: Jason-2/3
  altimeter TEC (`PyVALION.download_Jason_TEC`) or Madrigal GNSS TEC
  (instrument code 8000). **The ionosonde `TEC` column is not independent** — it
  is computed from the station's own fitted profile

---

## 7. Data — working, with measured costs

All three sources were tested end to end against live servers. Fetchers are in
`src/iricoeff/`; `src/data/README.md` in the predecessor repo has longer notes.

```bash
python -m iricoeff.stations        --out data/stations.json --spread 20
python -m iricoeff.fetch_ionosonde --years 2010-2020 --out data/labels
python -m iricoeff.fetch_drivers   --years 2009-2021 --out data/drivers.parquet
python -m iricoeff.fetch_irtam     --start 2015-03-15 --end 2015-03-25 --cadence 60 --out data/irtam
```

### Labels — ionosonde characteristics

`DIDBGetValues`, the endpoint `PyVALION.download_GIRO_parameters` calls, returns
**HTTP 404** while every other servlet on `lgdc.uml.edu` is healthy (and the
host itself intermittently 504s). **NOAA mirrors the whole GIRO archive as
static files**, which is faster, trivially parallel, and also carries the
electron density profiles:

```
https://data.ngdc.noaa.gov/instruments/remote-sensing/active/
    profilers-sounders/ionosonde/data/{URSI}/{year}/...
```

| | `daily` route | `sao` route |
|---|---|---|
| Granularity | one file per station-day (~94 KB) | one file per sounding (~5.5 KB) |
| Parameters | foF2, hmF2, foF1, hmF1, foE, foEs, TEC | full 49-char URSI set **incl. B0, B1** + 91-point EDP |
| Measured rate | ~50 files/s over 16 connections | ~250 files/s |
| Full 11 years | **~1.5 h, ~30 GB transferred** | ~92M files, days |
| Verdict | **default** | subsample `--cadence 60`, or for E5 |

Measured: **76,725 records for BC840/2015 in 5.7 s.**

PyVALION is still worth installing for `find_G_and_y` (station forward
operator), `find_residuals`, `robust_iterative_filter` and `download_Jason_TEC`.
Only its GIRO downloader is unusable.

### Drivers

**SPDF yearly OMNI2 flat files**, not the OMNIWeb CGI: one 2.8 MB fixed-width
file per year, so a solar cycle is **11 requests**. Yields hourly `f107,
f107_81, kp, ap, dst, ae`. Sanity check: 2015 Dst minimum of **−234 nT**
recovers the St Patrick's Day storm.

- **Fetch one extra year on each end** — `f107_81` is an 81-day centred mean, so
  the first and last 40 days come back NaN.
- **SymH is not in OMNI2 hourly**; it exists only in the 1-minute product. Dst
  is the hourly equivalent.

### Benchmark — IRTAM coefficients

Obtainable for arbitrary past timestamps as plain text from GAMBIT:

```
https://lgdc.uml.edu/rix/gambit-coeffs?time=YYYY.MM.DDThh:mm&charName={foF2|hmF2|B0|B1}
```

Each response carries the coefficients **and the list of stations assimilated at
that moment** — which is what makes the split in §6 possible. Constraints:
**15 s minimum between requests** (a year at hourly cadence across four
characteristics is ~37 h, so pick event windows and run it in the background),
and the latest three days are not served.

> **Basis mismatch — do not compare coefficients directly.** IRTAM expands in
> the legacy Jones-Gallet basis, **14 temporal × 76 spatial**. PyIRI uses
> **11 × 900**. The two vectors are not comparable term by term. Evaluate both
> to foF2 fields and compare in MHz.

### Station inventory — measured 2026-10-27

| | |
|---|---|
| Station codes on the NOAA mirror | **161** |
| With verified coordinates | **91** |
| Unplaced but holding 2010–2020 data | **45** ← re-run when GIRO is up |
| With all 11 cycle years | **37** |
| Usable (located, ≥9 cycle years) | **48** |
| Worst void from nearest usable station | **5,076 km** (near 36°S 120°W) |

That 5,076 km is **seven times** the ~700 km the full basis can resolve. Earlier
drafts said "129 stations"; for a full-solar-cycle study the usable number is a
third of that. The voids are larger and the statistical power lower than
originally assumed.

### Data hygiene — four traps, all measured

1. **Missing values are not NaN.** Daily files write `0.000`, SAO files
   `9999.000`. `foF1` is absent from most night-time records (249 of 288 in a
   sample station-day), so a naive load teaches the model that foF1 collapses to
   zero every night. The fetchers mask both.
2. **Records are duplicated.** A day with 288 soundings parses to **301 rows**
   before deduplication — most records are written twice, each with its own
   repeated two-line header.
3. **Physically impossible values survive autoscaling.** BC840/2015 contains one
   `foF2 = 110 MHz` (real values top out near 15) and 123 `hmF2 < 150 km`. That
   is 0.2% of the station-year, but under a squared loss the single 110 MHz
   record carries the gradient of thousands of good ones. Filter on physical
   bounds and report how many records the filter removes. **The fetchers
   deliberately do not filter**, so the decision stays visible in your pipeline.
4. **Coverage is wildly uneven**, and day directories vanish in blocks
   (BC840/2015 has 343 of 365, days 041–060 absent).

Non-scientific traps: `pynasonde` 1.3.0 under-declares its dependencies, and the
GIRO/NOAA hosts are not trusted by Python's bundled certifi on at least one team
machine, so `sources.py` shells out to `curl` (which uses the OS trust store and
gives `--parallel` for free).

---

## 8. Prior art

**Ji et al. (2026)** — closest work, and it validates the premise. An MLP with 7
inputs (DoY, UT, lat, lon, alt, Kp, **IRI electron density**), one hidden layer
of 200, ReLU, dropout 0.1, L1 loss, Adam. That is exactly **E1 variant B**.
Trained on COSMIC-1 radio occultation 2007–2019, binned 5°×15°×15 km×1 h,
200–700 km. Results: CC 0.77→0.86, RMSE 0.26→0.21 (~19%), p<0.001, gains across
all Kp bands.

What it leaves untouched: **they trained on satellite data covering the whole
globe.** Nobody has asked what happens when the training data is a sparse,
clustered ground network. That gap is this project.

Two cautions from it. Their climatology baseline (a constant global bias) scored
*worse than IRI itself* (0.29 vs 0.26) — a reminder to build the baseline ladder
properly. And their independent ISR validation was **mixed**, with IRI winning
at several local times. Expect the same shape against independent TEC and decide
now how you will report it.

**IRTAM** — same data, same representation, assimilative. Reports that
corrections do not propagate far from assimilated stations, which is the main
risk to this project's premise and the reason week 1 exists.

**Also relevant:** GA-based CCIR refitting (the static version of this idea,
already taken); Liu et al. LSTM forecasting of SH coefficients (same technique,
different target); Meyer & Pebesma Area of Applicability (cite, do not
reinvent); hydrology PUB/LSTM work, where models transfer to 93–97% of ungauged
catchments — an encouraging precedent for the spatial-transfer question.

**Still to read:** the 2026 open-access review *Modeling and prediction of the
ionosphere with deep learning* (`https://www.oaepublish.com/articles/ir.2026.04`)
for remaining scoop risk.

---

## 9. Repo layout

```
iri-coefficient-nn/
├── OBJECTIVE.md               this file
├── README.md                  quickstart
├── requirements.txt
├── notes/
│   └── pyiri_source_map.md    file:line pointers into PyIRI 0.1.7
├── src/iricoeff/
│   ├── basis.py               ★ frozen forward operator; verified to 2.5e-15
│   ├── sources.py             endpoints + curl transport
│   ├── stations.py            inventory, spread selection, void measurement
│   ├── fetch_ionosonde.py     labels (daily + SAO routes)
│   ├── fetch_drivers.py       OMNI2 drivers
│   └── fetch_irtam.py         GAMBIT benchmark coefficients
├── scripts/                   experiment entry points (empty; start here)
├── tests/
│   └── test_basis.py          the one test that must never fail
└── data/                      gitignored; regenerate with the fetchers
```

**PyIRI is a pinned dependency (0.1.7), not vendored.** It is pip-installed with
its own coefficient files, so `import PyIRI` works anywhere and
`PyIRI.coeff_dir` resolves. Copying 22 MB of netCDF into this repo would only
create a stale fork. The reference repo is at `~/Desktop/NN-Project/PyIRI` at
tag `v0.1.7`.

---

## 10. Status

**Done and verified**

- Forward operator rebuilt and checked against PyIRI to 2.5e-15 (`basis.py`)
- Truncation confirmed to be a contiguous slice; head sizes tabulated
- All three data sources working, with measured timings
- Station inventory, spread selection, void measurement
- Prior art surveyed; Ji et al. assessed in full

**Next**

1. **Week-1 measurement** — decorrelation length, variance decomposition,
   least-squares ΔC vs. drivers. This is a decision gate; do not skip to
   training.
2. PyIRI baseline evaluation at stations, batched by day (measured 4.19 s per
   simulated day for 129 stations × 96 time frames → ~4.7 h for 11 years,
   embarrassingly parallel). Cache the basis and magnetic transforms.
3. Freeze the splits, including the IRTAM-never-saw split.
4. Baseline ladder 0–3.
5. E1.

**Open questions**

1. ~~Is the data reachable?~~ Resolved — see §7.
2. ~~Is historical IRTAM output obtainable?~~ Resolved — GAMBIT, with the
   assimilated-station list as a bonus.
3. **Quality filtering.** Contamination is ~0.2% of records but severe in
   magnitude. The `CS` confidence score that `DIDBGetValues` exposed is **not**
   recovered by the SAO parser, so the filter must be built from physical bounds
   plus `PyVALION.robust_iterative_filter`. Does losing CS change which records
   survive?
4. Which held-out year gives the most informative solar-activity extrapolation
   test?
5. How many SH terms should the correction span? Sweep it — truncation order is
   the regularization strength and arguably an experiment in its own right.
6. Is the residual dominated by the missing geomagnetic dependence or by the
   linear solar interpolation? **Week 1 should answer this and redirect effort.**
7. Should the network receive day-of-year? Monthly coefficient sets handle season
   coarsely, but effects like equinoctial asymmetry live inside a month. Cheap
   to ablate; decide explicitly rather than by default.
