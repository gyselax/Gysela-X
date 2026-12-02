# Flux-surface diagnostics for Gysela-X++ (C++) results

Python diagnostics computing flux-surface averages from Gysela-X++ output, read with
`gyselax.diagnostics.Field`:

- `GyselaX_initconfig.nc`: geometry (metric tensors, B, μ0J, R, Z, q), species (masses, charges, names), grids,
- `GyselaX_d<NNNNN>.nc`: `density_GC`, `parallel_momentum_GC`, `parallel_pressure_GC`, `perpendicular_pressure_GC`, `electrostatic_potential`, `particle_flux_GC_gradtor1`, `kinetic_energy_flux_GC_gradtor1`, `parallel_momentum_flux_GC_gradtor1`. Older outputs (before December 2026) saved `density`, `Upar`, `temperature` instead of the four moments; both are read (see "Saved moments").

The distribution function files (`GyselaX_fdistribu_d*_r*.nc`) are not used.

They follow `GAM_dynamics`: each diagnostic has `setup_<name>_parser(parser)` and `main(args=None)`, with `-i/--path`, `-t/--time` (int = timestep index, float = time) and `-o/--output`.

These tools replace the Fortran readers of `fsavg_tools/` (`magnetic_config_class`, `field3d_class`, `moments3d_class`, `fluxes3d_class`, `phi3d_class`, `species_class`, the `Collisions` reader): all reading goes through `Field`. The Fortran package stays as it is, validated, for Fortran runs.

What is implemented, validated and still to confirm: [`implementation_status.md`](implementation_status.md). Definitions and the Fortran ↔ C++ correspondence: Section 17 of `gc_moments_tex`.

## Requirements

Python ≥ 3.10 with `numpy`, `xarray`, `dask`, `netCDF4`, `matplotlib` (as `Field`), and `scipy` for the radial spline derivative (without it, 2nd-order differences are used and reported). The `gyselax` package provides `Field`; the tests run without it, with a copy of your `Field.py` in `tests/stub/`.

## Layout of the data

Every field is an xarray `DataArray` with named dimensions. In general it is `(time_diag, species, tor1, tor2, tor3)`:

| Dimension | Meaning |
|---|---|
| `tor1` | ρ, radial |
| `tor2` | θ, poloidal, periodic (period from `breakpoints_tor2`) |
| `tor3` | φ, toroidal, periodic; absent in a 2D run |
| `species` | species index; `electrostatic_potential` has none |

A 2D run is the special case without `tor3`. Nothing depends on the order of the dimensions in the files.

## Files

| File | Role |
|---|---|
| `geometry_X.py` | `GeometryX`: geometry from the initconfig; derives Js = √det g_ij, B_i = g_ij B^j, b_i, ∂B (splines), μ0J∥, Js_int. Same attribute names as the Fortran `MagneticConfig`; `fs_average` for any extra dims |
| `fields_X.py` | dataset names, `-t` selection, species table, `pointwise` (applies the numpy formulas on named dims), E×B and magnetic drifts, isotropic moments |
| `derivatives.py` | periodic spline / spectral / fd2 derivatives (θ, φ) and radial spline (ρ), numpy and xarray |
| `fsavg_quantities.py` | the formula library (sections A–F, unchanged from the Fortran version; its Fortran driver is replaced by `fsavg_profiles.py`) |
| `fsavg_profiles.py` | **diagnostic**: all flux-surface profiles vs time and species, saved and plotted |
| `radial_velocities.py` | **diagnostic**: radial GC velocity, saved total vs E×B (from Φ) + magnetic drift (from moments) |
| `temperature_ir.py` | **diagnostic**: `Tir` of the old post-processing vs ⟨T⟩ and ⟨nT⟩/⟨n⟩ |
| `collisions.py` | **diagnostic**: collisional relaxation tests, chosen with `--diag` (`relaxation`, `anisotropy`) |
| `plot_X.py` | shared plotting (navy, crimson, line styles) |
| `tests/` | 45 tests on synthetic runs in the Gysela-X++ file layout, read with your `Field` (2D and 3D, both dimension orders) |

## Command line

```bash
# All flux-surface profiles (time_diag, species, tor1): fsavg_profiles.nc + 2 figures
python fsavg_profiles.py -i SIMDIR
python fsavg_profiles.py -i SIMDIR -t 12 -s 0 -o ./figs      # up to timestep 12, species 0
python fsavg_profiles.py -i SIMDIR -t 300.                   # up to the time closest to 300

# Radial GC velocity at the last kept time: saved total vs ExB + magnetic drift
python radial_velocities.py -i SIMDIR -o ./figs
python radial_velocities.py -i SIMDIR --drift_scale 2      # check only: best ratio becomes 2 (N2)

# Temperatures: Tir (old definition), <nT>/<n>, <T>
python temperature_ir.py -i SIMDIR -o ./figs

# Collision tests (without --diag: list them)
python collisions.py -i SIMDIR
python collisions.py -i SIMDIR --diag relaxation --nu_ref 2.8235e-05 --tmin 100 --tmax 400 -o ./figs
python collisions.py -i SIMDIR --diag all --nu_ref 2.8235e-05 -o ./figs
python collisions.py -i SIMDIR --diag relaxation --nu_ref 2.8235e-05 --nu_ref_is AD  # other reading of nu_ref
```

`-t` keeps the times up to that timestep (int) or time (float), as in `GAM_dynamics`. Profiles are given at the last kept time, and every time is in the saved files.

**Drift factor (N2).** Gysela-X++ lengths are always in ρ_ref and times in Ω_c,ref⁻¹ (confirmed), as in Fortran: the E×B and magnetic drifts need no factor (λ = 1, the default). The geometry summary must read

```
lengths        R0 = 800, (R_max - R_min)/2 = 160: unit rho_ref -> drift_scale = 1 (default) (N2)
```

(here R₀/ρ_ref = 800 and a/ρ_ref = 1/ρ* = 160, as in the RH runs). For a run in another length unit L, the drifts carry λ = ρ_ref/L: `--rhostar` sets λ = ρ* (R_max − R_min)/2, `--a_code` replaces (R_max − R_min)/2 by a in code units, `--drift_scale` sets λ directly.

**Collision frequency.** `collisions.py` builds ν_ab from `--nu_ref` with A_D = √2 `nu_ref` (`--nu_ref_is AD_over_sqrt2`, default: `nu_ref` is the proton–proton Braginskii frequency at the reference values) or A_D = `nu_ref` (`--nu_ref_is AD`, ν smaller by √2). A constant factor √2 between τ_theo and the fits tells which one holds.

## In a script or notebook

```python
from gyselax.diagnostics.Field import Field
from geometry_X import GeometryX
import fields_X as fx

field = Field(path)
geom = GeometryX(field)                          # geometry, checks: geom.print_check()
n = fx.get_var(field, "density")                # density_GC (or density): (time_diag, species, tor1, tor2[, tor3])
n_fs = geom.fs_average(n)                        # (time_diag, species, tor1), lazy
G_fs = geom.fs_average(field["particle_flux_GC_gradtor1"])
V_eff = (G_fs / n_fs).compute()                  # effective radial GC velocity

vE_theta, vE_rho, _ = fx.exb_velocity(geom, field["electrostatic_potential"])
Gamma_E = geom.fs_average(n * vE_rho).compute()  # item 11, moment route (A1)

m = fx.moments(field)                            # n, Gpar, Ppar, Pperp, Pipar, U, T, exact
Ppar_fs = geom.fs_average(m["Ppar"])             # saved P_par (exact), or n T for older outputs (A2)

species = fx.species_table(field)                # {k: SpeciesInfo(index, name, As, Zs)}

# the numpy formulas, unchanged, with the same names as the Fortran MagneticConfig
import fsavg_quantities as fq
vB = fq.vB_rho_from_B(geom.Js, geom.B, geom.b_theta, geom.b_phi, geom.dB_dtheta, Zs=1.0)
```

## Saved moments

Confirmed by the Gysela-X++ developers (December 2026). All moments use d³v = 2π B*∥ dv∥ dμ (B*∥ included):

| Dataset | Moment | Older outputs |
|---|---|---|
| `density_GC` | n = ∫ f d³v | `density` |
| `parallel_momentum_GC` | n U∥ = ∫ f v∥ d³v (v∥ in √(T_ref/m_s), no mass factor) | `density` × `Upar` |
| `parallel_pressure_GC` | P∥ = ∫ f (v∥ − U∥)² d³v (frame of U∥) | — |
| `perpendicular_pressure_GC` | P⊥ = ∫ f μB d³v | — |
| (derived) | U∥ = n U∥ / n, T = (P∥ + 2P⊥)/(3n), Π∥ = ∫ f v∥² d³v = P∥ + (n U∥)²/n | `Upar`, `temperature` saved |

`fields_X` reads both formats: `get_var(field, "Upar")` or `"temperature"` returns the saved field or derives it (`DERIVED`), and `fx.moments(field)` returns n, n U∥, P∥, P⊥, Π∥, U∥, T with `exact = True` when the pressures are saved. Diagnostics run unchanged on older outputs, with P∥ = P⊥ = nT there.

## Exact and approximate results

- **Exact:** averages of saved fields: n, n·U∥, P∥, P⊥, n·T, the three GC fluxes, ⟨Φ⟩, and their ratios; `Tir`; with saved pressures also the poloidal flows of the magnetic drift and of parallel streaming (`nvpol_vD`, `nvpol_vpar`, items 4, 5; B*∥ → B in V_B), the magnetic-drift part of `radial_velocities`, T∥ and T⊥ (`--diag anisotropy`) and the B* correction.
- **(A1)** E×B items from `electrostatic_potential`: Φ instead of J0Φ, and B*∥ → B.
- **(A2)** older outputs only (no saved pressures), wherever P∥ and P⊥ are needed separately: P∥ = P⊥ = nT.

## Conventions (confirmed by the Gysela-X++ developers, November 2026)

They are the Fortran conventions, so the Fortran formulas apply unchanged and the defaults of the options are right.

| | Convention | Consequence | Option kept for checks |
|---|---|---|---|
| N1 | `vpar` and `Upar` in √(T_ref/m_s), the thermal speed of their own species | common velocity U/√A_s; kinetic energy v∥²/2 + μB | `--upar_unit` |
| N2 | lengths always in ρ_ref (`R_coord`, `Z_coord`, `R0`, metric), times always in Ω_c,ref⁻¹ | drifts b × ∇(·)/B with no factor; parallel streaming carries 1/√A_s | `--drift_scale`, `--rhostar`, `--a_code` |
| N3 | the temperature is the trace of the pressure tensor in the frame of U∥: 3nT = P∥ + 2P⊥ | `Tir` exact; P∥, P⊥ saved since December 2026 | `--temperature iso` |
| N4 | (tor1, tor2, tor3) right-handed: Js = +√det g_ij, as the Fortran `jacob_space` | signs of the E×B and magnetic drifts as in Fortran | — |

The "best ratio" of `radial_velocities.py` should now be 1 up to A1 (and A2 for older outputs).

Still to confirm:

- **`tor1`:** r in ρ_ref or a flux label, and the metric, `B_contra`, `mu0J_contra` given in the saved (tor1, tor2, tor3). For a near-circular geometry with tor1 = r: g₁₁ ≈ 1 and the last tor1 ≈ (R_max − R_min)/2 (both in the geometry check).
- **Minor radius:** whether a (hence ρ* = 1/a in ρ_ref) is saved, and under which name; `collisions --minor_radius` uses it.
- **Gyroaverage:** whether the fluxes use J0Φ (A1); the exact definitions of the kinetic energy and parallel momentum in the fluxes. (The moments contain B*∥: confirmed.)
- **Collisions:** whether `nu_ref` enters the operator as A_D/√2 or A_D (`--nu_ref_is`).

## Planned Gysela-X++ outputs

P∥ and P⊥ are saved since December 2026 (above). Still planned with the Gysela-X++ developers:

| Quantity | Definition | What it makes exact |
|---|---|---|
| J·E per species | Z_s ∫ f v_GC · (−∇J0Φ) d³v (− ∂ₜA∥ in electromagnetic runs), split into parallel and magnetic-drift parts | Joule / ohmic heating: Z_s × Fortran items 38 and 37 (`heatex_par`, `heatex_vD`); the E×B part is zero |

When it is saved, its dataset name goes into `fields_X.VARS`.

## Comparing with Fortran results

The two codes share m_p, e, B_ref (same time unit) but not n_ref, T_ref: Fortran uses the ions at r = a/2, Gysela-X++ the electrons on the axis. A Fortran value is the C++ value times

| Quantity | Factor |
|---|---|
| density | n_e(0)/n_i(a/2) |
| temperature, energy, Φ | T_e(0)/T_i(a/2) |
| velocity, length in ρ_ref | √(T_e(0)/T_i(a/2)) |
| time | 1 |

All factors are 1 for flat profiles with T_e = T_i (the RH runs). Details: Section 17.8 of the LaTeX note.

## Validation without Gysela-X++ source

The tests run your `Field` on synthetic runs written in the `cpp_structures.txt` layout. The xarray path is compared with independent numpy computations on the analytic geometry: profiles to ≤ 1e-12, a saved total flux built as E×B + magnetic drift recovered to 3e-15, and the relaxation times of collision tests recovered to ≤ 1e-8.

```bash
cd tests && pytest -q
```

## Integration into gyselax

The modules import each other by plain name (`import fields_X`). To move them into `gyselax/diagnostics/`, switch to package imports (`from gyselax.diagnostics import fields_X as fx`, ...) and register the four `setup_*_parser`/`main` pairs like `GAM_dynamics`.
