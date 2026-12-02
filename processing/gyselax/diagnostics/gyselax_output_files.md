# Gysela-X++ output files — content

Content of the three file families written by Gysela-X++, from `h5dump -H` on the run `RH_ref` (2D axisymmetric, 2 species, 64 × 64 grid in (tor1, tor2), 256 × 64 in (vpar, mu)). All are netCDF-4 (HDF5) files, read together by `gyselax.diagnostics.Field` into one xarray Dataset.

Shapes are those of this run. In the dump only sizes are given. The order of the dimensions is inferred from those sizes, and from the general case (species, tor1, tor2, tor3). `Field` and `fsavg_tools_X` access the dimensions by name, so the order never matters.

Meaning column:
- **plain text**: what the name and the size say;
- *(to confirm)*: a definition still to confirm with the Gysela-X++ developers (see `implementation_status.md`, A3).

**Units** (confirmed by the Gysela-X++ developers, November 2026): lengths always in ρ_ref, times always in Ω_c,ref⁻¹, `vpar` and `Upar` in √(T_ref/m_s) of their own species, masses in m_p, charges in e, B in B_ref, n in n_ref (electron density on the axis), T in T_ref (on the axis), Φ in T_ref/e. (tor1, tor2, tor3) is right-handed.

## 1. File families

| File | One file per | Time coordinate | Read by `Field` as | Fortran equivalent |
|---|---|---|---|---|
| `GyselaX_initconfig.nc` | run | `time_init` (scalar) | static part (no time dimension) | `magnet_config_r*.h5`, `init_state` (species), equilibrium profiles |
| `GyselaX_dNNNNN.nc` | diagnostic time | `time_diag` (scalar) | concatenated along `time_diag` (pattern `GyselaX_d*.nc`) | `sp<k>/moment3D`, `fluxes3D`, `Phi3D` |
| `GyselaX_fdistribu_dNNNNN_rRRRRR.nc` | snapshot × MPI process (`rRRRRR` = rank) | `time_fdistribu` (scalar) | blocks stitched over the distributed dimensions, then concatenated along `time_fdistribu` (pattern `GyselaX_fdistribu_d*.nc`) | 5D distribution-function saves |

`NNNNN` in `GyselaX_dNNNNN.nc` is the diagnostic index (e.g. `d00111`, `d00474`). In the `fdistribu` files it is the snapshot index, a separate counter (e.g. `d00004`, `d00011`, `d00022`). `Field` treats the bookkeeping scalars `id_run`, `iter_*` and `nb_*` as metadata.

## 2. Dimensions and coordinates

| Dimension | Size (this run) | Type | Meaning | Present in |
|---|---|---|---|---|
| `species` | 2 | int64 | species index (names in `names`, A_s in `masses`, Z_s in `charges`) | initconfig, d, fdistribu |
| `tor1` | 64 (8 per fdistribu file) | float64 | radial coordinate ρ (non-periodic; r in ρ_ref or a flux label: *to confirm*) | initconfig, d, fdistribu |
| `tor2` | 64 | float64 | poloidal angle θ, periodic, last point not repeated | initconfig, d, fdistribu |
| `tor3` | — (3D runs only) | float64 | toroidal angle φ, periodic, last point not repeated | 3D runs |
| `vpar` | 256 | float64 | parallel velocity grid, one grid shared by all species in units of √(T_ref/m_s) of each species (N1) | initconfig, fdistribu |
| `mu` | 64 | float64 | magnetic moment grid | initconfig, fdistribu |
| `metric1` | 3 | int64 | first component index of vectors and tensors (tor1, tor2, tor3) | initconfig |
| `metric2` | 3 | int64 | second component index of tensors | initconfig |
| `time_diag` | 1 per file | float64 scalar | time of the diagnostic (Ω_c,ref⁻¹) | d |
| `time_fdistribu` | 1 per file | float64 scalar | time of the snapshot (Ω_c,ref⁻¹) | fdistribu |

## 3. `GyselaX_initconfig.nc` (static)

### 3.1 Grids

| Dataset | Shape | Meaning | Used by `fsavg_tools_X` |
|---|---|---|---|
| `tor1`, `tor2` | (64), (64) | grid points in ρ and θ | grid, Δθ, radial axis |
| `vpar`, `mu` | (256), (64) | velocity grid | — |
| `breakpoints_tor1` | (64) | spline breakpoints in ρ (as many as points: non-periodic) | — |
| `breakpoints_tor2` | (65) | spline breakpoints in θ: N + 1 points, the last one closes the period | period L_θ (`derivatives.period_of`) |
| `breakpoints_tor3` | (N_φ + 1) | same in φ (3D runs only) | period L_φ |
| `breakpoints_vpar`, `breakpoints_mu` | (256), (64) | spline breakpoints in v∥, μ | — |
| `metric1`, `metric2` | (3), (3) | component indices of the stacked vectors and tensors | stacked fallback |

### 3.2 Species

| Dataset | Shape | Meaning | Used by |
|---|---|---|---|
| `species` | (2) | species index | species selection `-s` |
| `masses` | (2) | mass A_s in units of m_p | `species_table` (A_s) |
| `charges` | (2) | charge Z_s in units of e | `species_table` (Z_s) |
| `names` | (2), UTF-8 strings | species names | labels |

### 3.3 Geometry and magnetic field, on (tor1, tor2)

Each vector and tensor is saved twice: stacked, and as separate components. `GeometryX` reads the components and falls back on the stacked arrays when they are missing.

| Dataset | Shape | Meaning | Used by `GeometryX` as |
|---|---|---|---|
| `CovariantMetricTensor` | (metric1, metric2, tor1, tor2) = (3, 3, 64, 64) | covariant metric g_ij | fallback for the components |
| `CovariantMetricTensor_ij` (i, j = 1..3) | (64, 64) each | component g_ij | `g11` … `g33`; J_s = +√det g_ij (N4), B_i = g_ij B^j |
| `ContravariantMetricTensor` | (3, 3, 64, 64) | contravariant metric g^ij | fallback |
| `ContravariantMetricTensor_ij` | (64, 64) each | component g^ij | check g g⁻¹ = δ |
| `B_contra` | (metric1, tor1, tor2) = (3, 64, 64) | contravariant field B^i | fallback |
| `B_tor1_contra`, `B_tor2_contra`, `B_tor3_contra` | (64, 64) each | B^ρ, B^θ, B^φ | `B_rho_contra`, `B_theta_contra`, `B_phi_contra`; b_i = B_i/B; q check |
| `B_norm` | (64, 64) | \|B\| (B_ref) | `B`; ∂B/∂ρ, ∂B/∂θ (splines); check B² = B_i B^i |
| `mu0J_contra` | (3, 64, 64) | μ₀ J^i | fallback |
| `mu0J_tor1_contra`, `mu0J_tor2_contra`, `mu0J_tor3_contra` | (64, 64) each | μ₀ J^ρ, μ₀ J^θ, μ₀ J^φ | μ₀J∥ = μ₀ J^i B_i / B (B* correction) |
| `R_coord` | (64, 64) | major-radius coordinate R(ρ, θ), in ρ_ref | orientation check; half width (R_max − R_min)/2 → length unit (N2) |
| `Z_coord` | (64, 64) | vertical coordinate Z(ρ, θ), in ρ_ref | orientation check (N4) |

### 3.4 Radial profiles, on tor1

| Dataset | Shape | Meaning | Used by |
|---|---|---|---|
| `safety_factor_tor1` | (64) | q(ρ) | `q`; check against (1/2π)∮ B^φ/B^θ dθ |
| `pressure_tor1` | (64) | equilibrium pressure profile (MHD equilibrium) | — |
| `current_tor1` | (64) | equilibrium current profile | — |
| `dPsidr_tor1` | (64) | dψ/dρ, radial derivative of the poloidal flux | — |

### 3.5 Initial / equilibrium state of each species, on (species, tor1, tor2)

| Dataset | Shape | Meaning | Used by |
|---|---|---|---|
| `density_equil` | (2, 64, 64) | equilibrium density n_eq,s (n_ref) | — (reference for δn) |
| `temperature_equil` | (2, 64, 64) | equilibrium temperature T_eq,s (T_ref) | `temperature_ir`: T_equil curve |
| `Upar_equil` | (2, 64, 64) | equilibrium parallel flow U_eq,s | — |
| `density_fluct` | (2, 64, 64) | initial density perturbation added to the equilibrium | — |

### 3.6 Scalars

| Dataset | Meaning | Used by |
|---|---|---|
| `R0` | major radius R₀/ρ_ref (800 in the RH runs) | length-unit check (N2) in `GeometryX.summary()` |
| `q0`, `qa` | safety factor on the axis and at the edge (input of the q profile) | summary |
| `kappa`, `delta` | elongation and triangularity | summary |
| `beta` | plasma β (input `beta_toro`) | summary |
| `time_init` | initial time (Ω_c,ref⁻¹) | summary |

## 4. `GyselaX_dNNNNN.nc` (one per diagnostic time)

Fields on (species, tor1, tor2) in a 2D run, (species, tor1, tor2, tor3) in 3D. The potential has no species dimension. The moments changed in December 2026 (dump of `GyselaX_d01900.nc`, 128 × 128 grid): all are integrals over d³v = 2π B*∥ dv∥ dμ (B*∥ included, confirmed).

| Dataset | Shape (2D, 128 × 128 run) | Shape (3D) | Meaning | Used by (`VARS` key) |
|---|---|---|---|---|
| `time_diag` | scalar | scalar | time (Ω_c,ref⁻¹) | time axis, `-t` |
| `species`, `tor1`, `tor2` | (2), (128), (128) | + `tor3` | coordinates | — |
| `density_GC` | (2, 128, 128) | (2, N_ρ, N_θ, N_φ) | n_s = ∫ f d³v (n_ref) | `density` |
| `parallel_momentum_GC` | (2, 128, 128) | idem | n_s U∥,s = ∫ f v∥ d³v, v∥ in √(T_ref/m_s) (N1), no mass factor (confirmed) | `parallel_momentum`; U∥ = this / n (`Upar`, derived) |
| `parallel_pressure_GC` | (2, 128, 128) | idem | P∥,s = ∫ f (v∥ − U∥)² d³v, frame of U∥ (confirmed) | `Ppar` |
| `perpendicular_pressure_GC` | (2, 128, 128) | idem | P⊥,s = ∫ f μB d³v (confirmed) | `Pperp`; T = (P∥ + 2P⊥)/(3n) (`temperature`, derived) |

Older outputs (`RH_ref`, November 2026, 64 × 64) saved instead:

| Dataset | Meaning | Used by |
|---|---|---|
| `density` | n_s = ∫ f d³v | `density` |
| `Upar` | U∥,s = ∫ f v∥ d³v / n_s (per-species thermal unit, N1) | `Upar`; n U∥ derived |
| `temperature` | T_s: trace of the pressure tensor in the frame of U∥, 3nT = P∥ + 2P⊥ (N3) | `temperature`; P∥ = P⊥ = nT where needed separately (A2) |

The unchanged datasets:

| Dataset | Shape (2D) | Shape (3D) | Meaning | Used by (`VARS` key) |
|---|---|---|---|---|
| `electrostatic_potential` | (64, 64) | (N_ρ, N_θ, N_φ) | Φ (T_ref/e) | `phi`: E×B drift (A1), ⟨Φ⟩ |
| `particle_flux_GC_gradtor1` | (2, 64, 64) | idem | ∫ f v_GC·∇ρ d³v: radial particle flux of all guiding-centre drifts (E×B + magnetic) | `particle_flux`: exact V_GC = ⟨Γ⟩/⟨n⟩ |
| `kinetic_energy_flux_GC_gradtor1` | (2, 64, 64) | idem | ∫ f E v_GC·∇ρ d³v, E = v∥²/2 + μB (N1; exact definition *to confirm*) | `energy_flux` |
| `parallel_momentum_flux_GC_gradtor1` | (2, 64, 64) | idem | ∫ f v∥ v_GC·∇ρ d³v (new in C++) | `momentum_flux` |

## 5. `GyselaX_fdistribu_dNNNNN_rRRRRR.nc` (one per snapshot and MPI process)

| Dataset | Shape (this file) | Meaning |
|---|---|---|
| `fdistribu` | (species, tor1, tor2, vpar, mu) = (2, 8, 64, 256, 64) | distribution function f on the block of the grid held by process `RRRRR`: 8 of the 64 radial points |
| `species`, `tor1`, `tor2`, `vpar`, `mu` | (2), (8), (64), (256), (64) | coordinates of the block (`tor1`: the 8 local points) |
| `time_fdistribu` | scalar | time of the snapshot (Ω_c,ref⁻¹) |
| `id_fdistribu` | scalar int64 | index of the snapshot |
| `id_diag` | scalar int64 | index of the diagnostic output at that time |
| `id_run` | scalar int64 | index of the run (restart) |
| `iter_glob` | scalar int64 | global iteration number |

`Field` takes the block of each process from the first snapshot and rebuilds the global grid. It stitches the blocks lazily (dask) and reads the scalars from the file of process 0. In 3D, `fdistribu` has a `tor3` dimension as well. `fsavg_tools_X` does not use these files: all its diagnostics work from the moments and fluxes in `GyselaX_d*.nc`.

## 6. 2D and 3D runs

| | 2D (this run) | 3D |
|---|---|---|
| `GyselaX_d*.nc` fields | (species, tor1, tor2) | (species, tor1, tor2, tor3), e.g. (2, 64, 64, 64) |
| `electrostatic_potential` | (tor1, tor2) | (tor1, tor2, tor3) |
| geometry | (tor1, tor2) | (tor1, tor2) if axisymmetric, else with `tor3` (`GeometryX` handles both) |
| flux-surface average | Σ_θ A J_s Δθ / Σ_θ J_s Δθ (L_φ = 2π factor cancels) | Σ_θ,φ A J_s Δθ Δφ / Σ_θ,φ J_s Δθ Δφ |

## 7. Not in the Gysela-X++ output (compared with Fortran)

- ~~P∥ and P⊥ separately~~: saved since December 2026 (`parallel_pressure_GC`, `perpendicular_pressure_GC`, Fortran `Ppar_GC_3D`, `Pperp_GC_3D`). Older outputs save only their trace.
- The split of the GC fluxes into E×B and magnetic-drift parts (Fortran `Gamma_vE_r_3D`, `Q_vE_*`, `Q_vD_*`). Only the totals are saved; the E×B part is rebuilt from Φ (A1).
- Trapped-particle moments (`n_trap_GC_3D`, `Pperp_trap_GC_3D`).
- J·E, the field–particle energy exchange (Joule / ohmic heating): Fortran `heatex_par`, `heatex_vD` (1D profiles of the flux-surface diagnostic). **To be added** (decided).
- Flux-surface-averaged 1D profiles (Fortran `rprof`, `stress_FSavg`, `dens_FSavg`): computed by `fsavg_profiles.py`.
- Collision frequencies (Fortran `collisions_dNNNNN.h5`, `nu_ab`): rebuilt from the input `nu_ref` (`collisions.py`).
- The input parameters ρ* (`rhostar`), the minor radius a and `nu_ref`: not in this `GyselaX_initconfig.nc` (whether a is saved in newer versions is *to confirm*). With lengths in ρ_ref, ρ* = 1/a; `--nu_ref` and `--minor_radius` are passed on the command line.
