# PyIRI source map

Line numbers are for **PyIRI 0.1.7** (repo tag `v0.1.7`, commit `c0a50e0`).
Verify before trusting them after an upgrade; `basis.py`'s self-check is the
real guard.

Reference checkout: `~/Desktop/NN-Project/PyIRI`
Installed package: `site-packages/PyIRI` (same version, with coefficients)

## The pieces this project depends on

| What | Where | Why it matters |
|---|---|---|
| **The contraction** | `sh_library.py:167` | `oe.contract('ij,opjk,kil->oilp', F_FS, C, F_SH)`. Linear in `C`, which is the whole basis of the method |
| Magnetic coordinate conversion | `sh_library.py:120-146` | the basis is in quasi-dipole latitude and **MLT**, not lat/lon/UT |
| Coefficient loader | `sh_library.py:1302` | `load_coeff_matrices` returns a `(6, 2, 11, 900)` masked array |
| Real spherical harmonics | `sh_library.py:1792` | `real_SH_func(theta, phi, lmax=29)`; mode `(l,m)` at row `l*(l+1)+m` |
| Real Fourier series | `sh_library.py:1898` | `real_FS_func(aUT, N_FS_c)`; pass `11//2+1 = 6` for an 11-term real basis |
| Apex transform | `sh_library.py:1689` | `Apex(lat, lon, dtime, 'GEO_2_MLT')`; also `Apex_geo_qd` at 1583 |
| Top-level monthly params | `sh_library.py:50` | `IRI_sh_params(year, month, aUT, alon, alat, ...)`. The oracle `basis.py` is checked against |
| Single-day densities | `sh_library.py:359` | `IRI_density_1day(year, month, day, aUT, alon, alat, aalt, F107)`. **Note the complete absence of any geomagnetic argument.** |

## Identified weaknesses, where the headroom is

| What | Where | Note |
|---|---|---|
| **Linear solar interpolation** | `main_library.py:2711` | `solar_interpolate` interpolates linearly between two anchors only. A candidate explanation for much of the residual; the gate should test it against the geomagnetic hypothesis. |
| **Density clamping** | `main_library.py:3420` | `limit_Nm` clamps densities that go negative under high-F10.7 extrapolation. Introduces a discontinuity the residual target inherits, which is the reason E1 variants C and D may lose at high solar activity. |
| Monthly-mean coefficients | `sh_library.py:184` | `IRI_monthly_mean_par`; coefficients are monthly, with the magnetic transform taken on day 15 |
| Day-of-month correction | `main_library.py:2597` | `day_of_the_month_corr` |

## E5 (differentiable profile) hazards

| What | Where | Note |
|---|---|---|
| **Gradient singularity** | `sh_library.py:2104` | `Ramakrishnan_Rawer_function`: `NmF2 * fexp(-(sign(x) * abs(x)**B1)) / cosh(x)` with `x = (hmF2 - h) / B0`. Gradient w.r.t. `B1` involves `log|x|`, which diverges at the F2 peak where `x` approaches 0. **Clamp `|x|` to an epsilon.** |
| Topside Epstein | `main_library.py:2235` | `epstein_function_top_array` |
| Profile assembly | `sh_library.py:1962` | `EDP_builder_continuous` |
| Logistic blends | `edp_update.py:912, 947, 979` | `logistic_curve`, `drop_up`, `drop_down`. Plain sigmoids, differentiate fine; the two-branch form is overflow handling only |
| F1 occurrence probability | `sh_library.py:1545` | `Probability_F1_with_solzen` |

## Utilities worth knowing

| What | Where |
|---|---|
| Frequency to density | `main_library.py:1920` (`freq2den`), needed for E4 |
| EDP to vertical TEC | `main_library.py:3310` (`edp_to_vtec`) |
| Solar zenith on a grid | `main_library.py:1085` (`solzen_timearray_grid`) |

## Coefficient files

`PyIRI.coeff_dir` resolves to `site-packages/PyIRI/coefficients/` (22 MB total)

```
SH/      15 MB   foF2_URSI.nc, foF2_CCIR.nc, B0.nc, B1.nc, M3000F2.nc,
                 foEs.nc, hmF2_SHU2015.nc, hmF2_AMTB2013.nc
Apex/   2.7 MB   magnetic coordinate transforms
Es/     2.1 MB   sporadic E
IGRF/   1.6 MB   geomagnetic field
CCIR/   528 KB   legacy Jones-Gallet coefficients
URSI/   384 KB   legacy
```

The `SH/` files are the ones this project corrects. The `CCIR/` and `URSI/`
directories hold the *legacy* 13 by 76 Jones-Gallet representation, the same
basis family IRTAM uses, and **not** the 11 by 900 basis PyIRI actually
evaluates. Do not
mix them up.
