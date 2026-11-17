# Flux-surface-averaged diagnostics — implementation status

Status of the Python post-processing against the quantities of the formula document (`gc_moments_tex`, item numbers as there). Two packages:

| Package | Code version | Reading | Status |
|---|---|---|---|
| `fsavg_tools_X/` | **Gysela-X++ (C++)**: `GyselaX_initconfig.nc`, `GyselaX_d*.nc` | `gyselax.diagnostics.Field` + `GeometryX` | Part A: implemented, tested on synthetic runs in the C++ layout; to run on a real run |
| `fsavg_tools/` | **Fortran GYSELA**: `magnet_config_r*.h5`, `sp<k>/moment3D`, `fluxes3D`, `Phi3D`, `rprof`, `collisions` | own reader classes | Part B: validated on `DAC_INPUT.PRINTVAL_SAVE_3DFLUXES`; frozen |

The formula library `fsavg_quantities.py` (sections A–F) is the same in both packages. Definitions and the Fortran ↔ C++ correspondence are in Section 17 of `gc_moments_tex`.

Status symbols:
- ✅ validated against an independent reference
- 🧪 implemented, and checked against independent numpy computations on synthetic runs in the C++ file layout (read with `Field`); not yet run on Gysela-X++ data
- 🟡 implemented, depends on an approximation (A1, A2) or on a fact still to confirm
- ⬜ not possible with the saved Gysela-X++ data, or not implemented

---

# Part A — Gysela-X++ (C++)

## A1. What Gysela-X++ saves and how it is used

| Gysela-X++ dataset | Dims | Definition (N1–N4 confirmed) | Used for |
|---|---|---|---|
| `density` | (t, s, ρ, θ[, φ]) | n = ∫ f d³v (guiding centres) | item 1, every weight ⟨n·⟩ |
| `Upar` | (t, s, ρ, θ[, φ]) | U = ∫ f v∥ d³v / n, per-species units (N1) | Γ∥ = nU, V∥, `Tir`, item 5 |
| `temperature` | (t, s, ρ, θ[, φ]) | trace in the frame of U (N3): 3nT = P∥ + 2P⊥ | pressure, `Tir` (exact), ν, magnetic drift (A2: P∥ = P⊥ = nT) |
| `electrostatic_potential` | (t, ρ, θ[, φ]) | Φ (or J0Φ: unknown, A1) | items 2, 3, 11, 12 (moment route), ⟨Φ⟩ |
| `particle_flux_GC_gradtor1` | (t, s, ρ, θ[, φ]) | ∫ f **v**_GC·∇ρ d³v, all drifts | items 11 + 13 (total), effective velocity |
| `kinetic_energy_flux_GC_gradtor1` | (t, s, ρ, θ[, φ]) | ∫ f E **v**_GC·∇ρ d³v, E = v∥²/2 + μB (N1) | items 21 + 23 + 24 + 26 (total) |
| `parallel_momentum_flux_GC_gradtor1` | (t, s, ρ, θ[, φ]) | ∫ f v∥ **v**_GC·∇ρ d³v | new: radial flux of parallel momentum |
| `density_equil`, `temperature_equil`, `Upar_equil` | (s, ρ, θ) | initial / equilibrium profiles | references |
| `fdistribu` | (t_f, s, ρ, θ[, φ], v∥, μ) | f | not used |

## A2. Quantities

| # | Quantity | Formula used | Where | Status | Notes |
|---|---|---|---|---|---|
| 1 | density | ⟨n⟩ | `fsavg_profiles`: `density` | 🧪 exact | |
| — | parallel flux, velocity | ⟨nU⟩, ⟨nU⟩/⟨n⟩ | `parallel_flux`, `Upar_eff` | 🧪 exact | U per species (N1) |
| — | pressure, temperature | ⟨nT⟩, ⟨nT⟩/⟨n⟩, ⟨T⟩ | `pressure`, `temperature`; `temperature_ir` | 🧪 exact | |
| — | `Tir` (old definition) | ⟨nT⟩/⟨n⟩ + ⟨nU²⟩/(3⟨n⟩) | `Tir`; `temperature_ir` (`fsavg_temperature_ir`) | 🧪 exact | needs only the trace 3nT = P∥ + 2P⊥ (N3) |
| 2 | poloidal flow, E×B | ⟨n V_E,θ⟩ | `nvpol_vE` | 🟡 | A1 |
| 3 | same, n = 0 | ⟨n ⟨V_E,θ⟩_φ⟩ | `nvpol_vEn0` | 🟡 | A1; = item 2 in 2D |
| 4 | poloidal flow, magnetic drift | ⟨(Π∥+P⊥) V_B,θ⟩ | — | ⬜ | possible with A2 (isotropic T); not computed |
| 5 | poloidal flow, parallel streaming | ⟨Γ∥ b_θ + Π∥ (j_θ − κ b_θ)⟩ | — | ⬜ | needs Π∥ (A2) and whether the moments contain B*∥ |
| 6, 7 | P⊥, P∥ separately | | — | ⬜ | only the trace saved; P∥, P⊥ to be saved (decided) |
| 8 | Π∥ | nT + nU² | (in `Tir`) | 🟡 | A2 |
| 11 | particle flux, all drifts | ⟨`particle_flux_GC_gradtor1`⟩ | `particle_flux_GC` | 🧪 exact | E×B + magnetic drift together |
| 11 | E×B part, moment route | ⟨n V_E^ρ⟩ | `Gamma_vE_r` | 🟡 | A1 |
| 12 | n = 0 E×B part | ⟨n ⟨V_E^ρ⟩_φ⟩ | `Gamma_vEn0_r` | 🟡 | A1 |
| 13 | magnetic-drift part | ⟨(2nT + nU²) V_B^ρ⟩ | `radial_velocities`: `V_D_*` | 🟡 | A1 (B*∥ → B), A2 |
| 21–26 | heat fluxes, all drifts, par + perp | ⟨`kinetic_energy_flux_GC_gradtor1`⟩ | `energy_flux_GC` | 🧪 exact | not split into E/D and par/perp |
| — | radial flux of parallel momentum | ⟨`parallel_momentum_flux_GC_gradtor1`⟩ | `momentum_flux_GC` | 🧪 exact | related to Section 5 (items 14–20) |
| — | radial velocities | ⟨Γ_GC⟩/⟨n⟩ (exact), ⟨V_E^ρ⟩, ⟨nV_E^ρ⟩/⟨n⟩, V_D, V_E + V_D | `fsavg_profiles`, `radial_velocities` | 🧪 / 🟡 | the saved total checks E + D: "best ratio" |
| — | zonal potential | ⟨Φ⟩ | `phi_zonal` | 🧪 exact | RH / GAM tests |
| — | collisions: V∥, T relaxation (old 104) | τ_V, τ_T vs fits | `collisions --diag relaxation` | 🟡 | ν from `--nu_ref` (A_D/√2 or A_D, to confirm) or constants |
| — | collisions: T∥ − T⊥ (old 103) | τ = 1/(1.6 ν_aa) | `collisions --diag anisotropy` | ⬜ | T∥, T⊥ not saved yet; runs when saved (`--tpar_name`, `--tperp_name`) |
| 35–38 | J·E: field–particle energy exchange (Joule / ohmic heating) | J_s·E = Z_s × (items 37 + 38 (+ 35, 36)); E×B part zero | — | ⬜ | to be saved by Gysela-X++ (decided); from the saved fields it needs A1 and A2 |
| 9–10, 14–20, 22, 25, 27–65 | | | | ⬜ | as for Fortran, Part B |

## A3. Conventions

Confirmed by the Gysela-X++ developers (November 2026). They are the Fortran conventions, so the Fortran formulas apply unchanged and the option defaults are right.

| | Convention | Consequence | Option kept for checks |
|---|---|---|---|
| N1 | `vpar`, `Upar` in √(T_ref/m_s), the thermal speed of their own species; E = v∥²/2 + μB | common velocity U/√A_s | `--upar_unit species/common` |
| N2 | lengths always in ρ_ref (`R_coord`, `Z_coord`, `R0`, metric), times always in Ω_c,ref⁻¹ | drifts b×∇(·)/B with no factor (λ = 1, default); parallel streaming carries 1/√A_s; `GeometryX.summary()` must read `unit rho_ref` | `--drift_scale`, `--rhostar`, `--a_code` (runs in another length unit L: λ = ρ_ref/L) |
| N3 | `temperature` is the trace in the frame of `Upar`: 3nT = P∥ + 2P⊥ | `Tir` exact; P∥ = P⊥ = nT separately is A2 | `--temperature iso` |
| N4 | (tor1, tor2, tor3) right-handed: Js = +√det g_ij (as Fortran `jacob_space` > 0) | E×B and magnetic-drift signs as in Fortran | — |

The "best ratio" of `radial_velocities` should now be 1 up to A1 and A2; it measures these approximations.

Still to confirm:

| | Question | How the data show it | Option |
|---|---|---|---|
| `tor1` | r in ρ_ref or a flux label; metric, `B_contra`, `mu0J_contra` given in the saved (tor1, tor2, tor3) | near-circular geometry with tor1 = r: g₁₁ ≈ 1, last tor1 ≈ (R_max − R_min)/2 | — |
| a | is the minor radius (hence ρ* = 1/a in ρ_ref) saved, under which name | (R_max − R_min)/2 = a if the grid ends at the edge | `--minor_radius` (collisions) |
| A1 | do the saved GC fluxes use J0Φ, do the moments contain B*∥; definitions of kinetic energy and parallel momentum in the fluxes | E×B part vs saved total; relaxation offset | `--bstar_correction` |
| ν | `nu_ref` = A_D/√2 (proton–proton Braginskii frequency at the reference values, RH note App. D) or A_D | `collisions`: constant factor √2 between τ_fit and τ_theo | `--nu_ref`, `--nu_ref_is AD_over_sqrt2/AD`, `--nu_ab`, `--nu_ba`, `--nu_aa` |

### Outputs to be added to Gysela-X++ (decided)

| Quantity | Definition | Effect |
|---|---|---|
| P∥ | ∫ f (v∥ − U∥)² d³v, per species, 3D | items 6–8 exact; `--diag anisotropy` (T∥ = P∥/n) |
| P⊥ | ∫ f μB d³v, per species, 3D | with P∥: items 4, 13 and the B* correction without A2 |
| J·E | per species Z_s ∫ f v_GC·(−∇J0Φ) d³v (− ∂ₜA∥ in EM), split into parallel and magnetic-drift parts | Joule / ohmic heating exact: Z_s × items 38, 37 (`heatex_par`, `heatex_vD`) |

When saved, their names go into `fields_X.VARS`, and `isotropic_moments` is replaced by the saved P∥, P⊥.

### Fortran ↔ C++ units

Both codes use m_p, e, B_ref: same time unit Ω_c,ref⁻¹. Fortran takes n_ref, T_ref from the (first) ions at r = a/2, Gysela-X++ from the electrons on the magnetic axis. Fortran value = C++ value × factor (circular plasma, Eqs. 83–85 of the normalisation note):

| Quantity | Factor |
|---|---|
| density | n_e(0)/n_i(a/2) |
| temperature, energy, Φ | T_e(0)/T_i(a/2) |
| velocity, length in ρ_ref | √(T_e(0)/T_i(a/2)) |
| time | 1 |

Inputs: ρ*_C++ = √(T_e(0)/T_i(a/2)) ρ*_F; β_C++ = β_F n_e(0)T_e(0)/(n_i(a/2)T_i(a/2)); ν_ref/Ω_c,ref = ν*_F ρ*_F (a/R₀)^{5/2}/(q 2^{3/2}) × n_e(0)T_i(a/2)^{3/2}/(n_i(a/2)T_e(0)^{3/2}). All factors are 1 for flat profiles with T_e = T_i (RH runs). LaTeX: Section 17.8.

## A4. Infrastructure

| Component | File | What it does | Status |
|---|---|---|---|
| Reading | `gyselax.diagnostics.Field` (yours) | static + `time_diag` (+ `fdistribu`) into one xarray Dataset | used as is |
| Geometry | `geometry_X.py` (`GeometryX`) | g_ij, g^ij, B^i, \|B\|, μ0J^i, R, Z, q read (components or stacked); B_i, b_i, Js = √det g, Js_int, ∂B, μ0J∥ derived; same names as `MagneticConfig`; `fs_average` on named dims; checks: B² = B_iB^i, g g⁻¹ = δ, det g > 0, uniform θ/φ, q = (1/2π)∮B^φ/B^θ dθ; length unit from `R0` and (R_max − R_min)/2 (`half_width`, `length_unit`, `drift_scale`) | 🧪 (exact vs analytic geometry; 2D, 3D, both dim orders, stacked-only) |
| Data access | `fields_X.py` | names, `-t` truncation (GAM logic), species table, `pointwise` bridge to the numpy formulas, E×B and magnetic drifts, isotropic moments, drift factor options (`add_drift_scale_arguments`, `drift_scale_of`) | 🧪 |
| Derivatives | `derivatives.py` | periodic spline (4th order)/spectral/fd2, radial spline; numpy and xarray (named dims, dask) | 🧪 |
| Formulas | `fsavg_quantities.py` (A–F) | unchanged from Fortran version | ✅ (Part B) |
| Diagnostics | `fsavg_profiles.py`, `radial_velocities.py`, `temperature_ir.py`, `collisions.py` | `setup_*_parser` + `main`, outputs `.nc` + figures | 🧪 |
| Tests | `tests/` | 36 tests: synthetic C++-layout runs read by your `Field` (stub `gyselax` package with a verbatim copy of `Field.py`); xarray path vs numpy library ≤ 1e-12; saved total GC flux = E×B + magnetic drift recovered to 3e-15; wrong `drift_scale` detected; `--rhostar` recovers the drift factor; length unit detected; `--nu_ref_is AD` gives τ_theo × √2; τ recovered ≤ 1e-8 | ✅ all passing |

## A5. Next steps (Gysela-X++)

1. Run `fsavg_profiles.py` and `radial_velocities.py` on a Gysela-X++ run with the defaults: the geometry summary must read `unit rho_ref`; the "best ratio" measures A1 and A2.
2. ~~Confirm N1–N4~~: confirmed by the developers (A3). Still open: `tor1`, the saved minor radius, A1 and the flux definitions, `nu_ref` (A3).
3. Same physical case in Fortran and C++: compare `fsavg_profiles.nc` with the Fortran `rprof` / `fsavg_tools` profiles (density, ⟨Φ⟩, `Tir`, total fluxes).
4. RH collisional test: `collisions --diag relaxation` needs two species; for the zonal-flow test, ⟨Φ⟩(t) is in `fsavg_profiles.nc` (`phi_zonal`). The relaxation fits settle `--nu_ref_is` (factor √2 in τ).
5. ~~Ask for P∥, P⊥~~: decided, with J·E (A3). When saved: add their names to `fields_X.VARS`, use them in place of A2, run `--diag anisotropy`, and add J·E profiles to `fsavg_profiles`.

---

# Part B — Fortran GYSELA (`fsavg_tools/`, validated)

Validation run: `DAC_INPUT.PRINTVAL_SAVE_3DFLUXES`, step `d00006`, $t = 1.2$, $N_\varphi = 1$.
- **sp0** = ions (deuterium, $A_s = 2$, $Z_s = 1$)
- **sp1** = electrons ($A_s = 0.01$, $Z_s = -1$)

## B1. Quantities

Status:
- ✅ validated against GYSELA's own `rprof` profiles on the run above
- 🟡 implemented and tested on synthetic data, not yet validated on a run
- ⬜ not implemented

| # | Quantity | Formula used | Function / source | Status | Notes |
|---|---|---|---|---|---|
| 1 | density $\langle n\rangle$ | $\langle n\rangle_{FS}$ | `fsavg_density(n=mom.n)` | ✅ exact | round-off |
| 2 | poloidal flow, $E\times B$ | $\langle n\,V_{E,\theta}\rangle$ | `fsavg_nvpol_vE` + `vE_etheta_from_phi`, `Phi3D.gradient` | ✅ | validated with `compare_rprof_phi.py` vs `nvpolGC_vE_rtheta` (A1: $\Phi$ for $\mathcal J_0\Phi$, $B^*\to B$) |
| 3 | same, $n=0$ part | $\langle n\,\langle V_{E,\theta}\rangle_\varphi\rangle$ | `fsavg_nvpol_vEn0` | ✅ | validated with `compare_rprof_phi.py` vs `nvpolGC_vEn0_rtheta`; equals item 2 when $N_\varphi=1$ |
| 4 | poloidal flow, magnetic drift | $\langle K_B(\mathcal D V_{B,\theta} + P_\perp V_{B,\mathrm{rip},\theta})\rangle$ | `fsavg_nvpol_vD` + `vB_etheta_from_B`, `drift_weight` | 🟡 | needs $Z_s$ (now known); reference: `nvpolGC_vD_rtheta` |
| 5 | poloidal flow, parallel streaming | $\langle \Gamma_\parallel b_\theta + \Pi_\parallel(j_\theta - \kappa\,b_\theta)\rangle$ | `fsavg_nvpol_vpar` + `b_etheta_from_B`, `j_etheta_from_J`, `bstar_kappa` | ✅ | needs the κ correction for the $B^*$ in the saved moments |
| 6 | perpendicular pressure | $\langle P_\perp\rangle$ | `fsavg_pressure_perp(Pperp=mom.Pperp)` | ✅ exact | round-off |
| 7 | parallel pressure | $\langle \Pi_\parallel - \Gamma_\parallel^2/n\rangle$ (= `Ppar_GC`) | `fsavg_pressure_par(Ppar=mom.Ppar)` | ✅ exact | round-off; local $V_{GC}$ subtracted before averaging |
| 8 | parallel stress | $\langle \Pi_\parallel\rangle$, $\Pi_\parallel = P_\parallel + nV^2$ | `fsavg_stress_par(Pipar=mom.Pipar)` | 🟡 | built from validated $P_\parallel$, $n$, $V$; no guiding-centre reference in `rprof` |
| — | temperature `Tir` (old post-processing) | $c_P\langle \Pi_\parallel/2 + P_\perp\rangle/\langle n\rangle$, $c_P = 1/(\tfrac12+\texttt{ipow})$ | `fsavg_temperature_ir`, `fsavg_stress_part`, `pressure_coeff` | ✅ | vs `stress_FSavg/dens_FSavg`: ions 1.0e-3 ($\mathcal J_0$ on $f$) |
| 11 | particle flux, $E\times B$ | $\langle \int f v_E^\rho\rangle$ | **exact**: `fs_average(A=flx.Gamma_vE_r)` | ✅ exact | round-off |
|  |  | $\langle n V_E^\rho\rangle$ (A1) | moment-based: `fsavg_Gamma_vE_r` + `vE_rho_from_phi` | ✅ | validated with `compare_rprof_phi.py` vs `nvrGC_vE_rtheta` and the exact `Gamma_vE_r_3D` (difference = size of A1) |
| 12 | particle flux, $n=0$ $E\times B$ | $\langle n\langle V_E^\rho\rangle_\varphi\rangle$ | `fsavg_Gamma_vEn0_r` | 🟡 | no saved 3D flux for the $n=0$ part; Φ from `Phi3D` |
| — | radial velocity, $E\times B$ | $\langle V_E^\rho\rangle$ (field) and $\langle\Gamma_E\rangle/\langle n\rangle$ (effective) | `fsavg_vE_r`; `effective_velocity` | ✅ | from Φ vs exact saved `Gamma_vE_r_3D`/n: ions 5.1e-3 (A1) |
| — | radial velocity, magnetic drift | $\langle \int f v_D^\rho d^3v / n\rangle$ (field) and $\langle\Gamma_D\rangle/\langle n\rangle$ | `fsavg_vD_r` + `vD_rho_fluid`; `effective_velocity` | 🟡 | needs $Z_s$; B* correction as item 13 |
| 13 | particle flux, magnetic drift | $\langle K_B(\mathcal D V_B^\rho + P_\perp V_{B,\mathrm{rip}}^\rho)\rangle$ | `fsavg_Gamma_vD_r` + `vB_rho_from_B`, `drift_weight` | 🟡 | needs $Z_s$ (now known); reference available: `nvrGC_vD_rtheta` |
| 21 | perp. heat flux, $E\times B$ | $\langle\int f\mu B\,v_E^\rho\rangle$ | **exact**: `fs_average(A=flx.Q_vE_r_Eperp)` | ✅ exact | round-off |
| 23 | perp. heat flux, magnetic drift | $\langle\int f\mu B\,v_D^\rho\rangle$ | **exact**: `fs_average(A=flx.Q_vD_r_Eperp)` | ✅ exact | about 1e-12 |
| 24 | par. heat flux, $E\times B$ | $\langle\int f\tfrac12 v_\parallel^2\,v_E^\rho\rangle$ | **exact**: `fs_average(A=flx.Q_vE_r_Epar)` | ✅ | about 5e-5 (velocity quadrature) |
| 26 | par. heat flux, magnetic drift | $\langle\int f\tfrac12 v_\parallel^2\,v_D^\rho\rangle$ | **exact**: `fs_average(A=flx.Q_vD_r_Epar)` | ✅ | about 5e-5 (velocity quadrature) |
| — | `Qpar_Epar_3D` | saved 3D flux | `flx.Qpar_Epar` (read only) | ⬜ | definition to confirm; not averaged or compared yet |
| — | trapped density and $P_\perp$ | saved 3D moments | `mom.n_trap`, `mom.Pperp_trap` (read only) | ⬜ | read, not averaged yet |
| 9–10 | toroidal momentum, polarisation torque | | | ⬜ | Section 3 |
| 14–20 | Reynolds stresses, $\mathrm dL_\varphi/\mathrm dt$ | | | ⬜ | Section 5 |
| 22, 25, 27–31 | $n=0$ heat fluxes, $\dot v_\parallel$ term, potential energy, time derivatives, $E_{kin}$ | | | ⬜ | Section 6 |
| 32–65 | sources, heat exchange, frame-of-flow fluxes, neoclassical tests, passing/trapped, flutter | | | ⬜ | Sections 7–12 |
| 0D | entropy, $L^2$ norm, kinetic energy | | | ⬜ | entropy and $L^2$ need $f$ itself |

## B2. Validation results (relative difference of flux-surface profiles vs GYSELA `rprof_GC2D`)

| Quantity | GYSELA dataset | ions (sp0) | electrons (sp1) |
|---|---|---|---|
| density | `densGC_rtheta` | 5.6e-16 | 6.7e-16 |
| $P_\perp$ | `PperpGC_rtheta` | 4.6e-16 | 4.6e-16 |
| $P_\parallel$ | `PparGC_rtheta` | 4.6e-16 | 4.6e-16 |
| $V_\parallel$ | `VparGC_rtheta` | 4.1e-6 | 4.3e-4 |
| $\Gamma_E$ (item 11) | `nvrGC_vE_rtheta` | 1.3e-15 | 1.2e-15 |
| $Q_{\perp,E}$ (21) | `QGC_perp_vE_rtheta` | 9.3e-16 | 1.4e-15 |
| $Q_{\parallel,E}$ (24) | `QGC_par_vE_rtheta` | 4.5e-5 | 2.8e-7 |
| $Q_{\perp,D}$ (23) | `QGC_perp_vD_rtheta` | 1.3e-12 | 1.5e-12 |
| $Q_{\parallel,D}$ (26) | `QGC_par_vD_rtheta` | 4.6e-5 | 6.3e-6 |
| $nV^\theta_\parallel$ (5), without κ | `nvpolGC_vpar_rtheta` | 1.3e+3 | 6.7 |
| $nV^\theta_\parallel$ (5), with κ | `nvpolGC_vpar_rtheta` | 8.2e-5 | 3.7e-7 |
| $V_E^\rho$ from `Phi3D` (A1) vs exact `Gamma_vE_r_3D`/n, field and effective | `example_radial_velocities.py` | 5.1e-3 | |
| `dens_FSavg` (J0 f) vs ⟨n_GC⟩ | `example_temperature.py`, `rprof_part` | 5.1e-4 | |
| `stress_FSavg` vs ⟨(Π∥+2P⊥)/3⟩ | `example_temperature.py`, `rprof_part` | 1.5e-3 | |
| `Tir` = stress/dens | `example_temperature.py`, `rprof_part` | 1.0e-3 | |

**Particle profiles** (`rprof_part`, shown as `info`): these match the guiding-centre ones for the electrons. For the ions, the particle density `dens_FSavg` $=\langle\int\mathcal J_0 f\rangle$ differs from the guiding-centre one by the finite-Larmor-radius term $\langle\int(\mathcal J_0-1)f\rangle$, which is $O(\rho_i^2)$ and vanishes for electrons. (Correction: this was earlier attributed to the polarisation density; `dens_FSavg` contains none.) `stress_FSavg` is $\tfrac23\langle\int\mathcal J_0 f E\rangle = \langle(\Pi_\parallel+2P_\perp)/3\rangle$, not $\langle\Pi_\parallel\rangle$; `compare_rprof.py` now compares it with that.

## B3. Infrastructure

| Component | File | What it does | Status |
|---|---|---|---|
| Flux-surface average | `fsavg_quantities.py` (`fs_average`, `phi_average`) | $\sum A\,J_s\,\Delta\theta\Delta\varphi / \int J_s$ for 2D or 3D geometry | ✅ validated |
| Magnetic configuration reader | `magnetic_config_class.py` (`MagneticConfig`) | reads `magnet_config_r*.h5`; orientation, periodic θ point, covariant/contravariant names, consistency checks, choice among restarts | ✅ checked on the run (all checks at round-off) |
| 3D file reader (shared) | `field3d_class.py` (`Field3DSet`) | finds `sp<k>` and `d<iter>`, reads `time_diag`, orients `(Nrho, Ntheta, Nphi)`, removes periodic points, checks grid vs config | ✅ |
| 3D moments | `moments3d_class.py` (`Moments3D`) | `n`, `V`, `Ppar`, `Pperp`, `n_trap`, `Pperp_trap`; derived `Gpar`, `Pipar` | ✅ |
| 3D fluxes | `fluxes3d_class.py` (`Fluxes3D`) | `Gamma_vE_r`, `Q_vE_r_E{par,perp}`, `Q_vD_r_E{par,perp}`, `Qpar_Epar`, totals | ✅ |
| Species constants | `species_class.py` (`Species`) | $A_s$, $Z_s$ from `hat_As[k]`, `hat_Zs[k]` of `sp<k>/.../init_state_r*.h5` (first restart by default); `nustar`, `rhostar`, `R0`, 1D initial profiles (`ns0`, `Ts0`, `coefNu`, ...); species files cross-checked; used by `compare_rprof.py` and printed by `main` | 🟡 tested on synthetic files; confirm that `hat_As`, `hat_Zs` equal the input values |
| Potential | `phi3d_class.py` (`Phi3D`, `d_periodic`, `d_radial`) | `Phi`; `gradient()`: θ, φ periodic cubic spline (4th order, via FFT) or spectral or fd2; ρ not-a-knot spline (scipy) or fd2; cached | ✅ checked on the run through items 2, 3, 11 |
| Driver | `fsavg_quantities.py` (`setup_fsavg_parser`, `main`) | Gysela-X++ convention; loops over species and steps, `-t` by index or time, `-s` species; reads and checks | 🟡 averages not yet computed or saved in `main` (output layout to choose) |
| Worked example | `example_fsavg.py` | one species and step: averages, table, plot | ✅ ran on the run |
| Validation tool (temporary) | `compare_rprof.py` | vs GYSELA `rprof_GC2D` / `rprof_part`, matched by time; navy–crimson plots | ✅ removable (delete it and its test) |
| Validation tool, $E\times B$ (temporary) | `compare_rprof_phi.py` | items 2, 3, 11 from `Phi3D` vs `rprof_GC2D`; item 11 vs `Gamma_vE_r_3D` | ✅ ran on the run; removable |
| Collisions | `collisions.py` (`Collisions`, `collision_series`, `theory_times`, `decay_time`, `DIAGS`, `setup_collisions_parser`, `main`) | reads `sp<k>/collisions/collisions_d*.h5` (`nu_ab` as Fortran `nu_ab(a, b, r)`, `V_para_rtheta`, `q_para_on_naTa_rtheta`); diagnostics chosen with `--diag` (several, or `all`; registered in `DIAGS`): `anisotropy`, relaxation of $T_\parallel - T_\perp$ of each species (old choice 103, $\tau = 1/(1.6\,\nu_{aa})$); `relaxation`, two-species relaxation of $V_\parallel$ and $T$ (old choice 104) from the 3D moments: $\tau_V$, $\tau_T$ theory vs fit, at one radius and as profiles; `Tir` or `iso` temperature; $B^*$ offset removed | 🟡 tested on synthetic files (exact $\tau$ recovered); to run on a collision test run |
| Tests | `test_*.py` | 73 tests on synthetic data with GYSELA's file layout; formulas checked against analytic averages, GYSELA's brackets, and analytic $v_\parallel$ moments for the $B^*$ correction | ✅ all passing |

## B4. Known approximations

| Approximation | Where | Size | Remedy |
|---|---|---|---|
| $\mathcal J_0\to 1$ (A1) | moment-based drift terms (items 2–4, 11–13 moment route) | FLR, larger for ions | use saved 3D fluxes where they exist (exact) |
| Φ derivatives not saved | items 2, 3, 11–12 moment route | spline: $O(h^4)$; poor if few φ planes (e.g. 4.5 % for mode 2 on 8 planes) | `--method spectral` for well-resolved fields |
| $B^*_\parallel$ in saved moments | every moment-based drift or $\mathbf b^*$ term | can dominate when the true flow is small (ions: about 1000 × signal for item 5) | κ correction (`bstar_kappa`), error $O(\kappa^2)$; done for item 5, to apply to items 2–4, 13 |
| uniform $\Delta\theta$, $\Delta\varphi$ | all averages | exact here (θ check 1e-16) | pass weights if a grid is non-uniform |

## B5. Status of the Fortran next steps

1. ~~Compute and save the averages in `main`~~: done for Gysela-X++ (`fsavg_profiles.py`); the Fortran driver stays read-only.
2. Validate items 4 and 13 (`nvpolGC_vD_rtheta`, `nvrGC_vD_rtheta`), with the κ correction.
3. ~~Run `compare_rprof_phi.py`~~: done, correct.
4. Confirm the definition of `Qpar_Epar_3D`.
5. ~~Read $A_s$, $Z_s$ from the run~~: done (`species_class.py`).
6. ~~Update the LaTeX document~~: Sections 16 (particle quantities, collisions) and 17 (Gysela-X++).
7. Run `collisions.py` on a two-species collision test run.
8. The attached `collisions.py` (Fortran) had a syntax error on the `run_anisotropy` docstring line; fixed in `fsavg_tools_X/collisions.py` (and to fix in the Fortran copy: put `data = anisotropy_data(...)` on its own line).
