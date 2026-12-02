"""Gysela-X++ results for the flux-surface diagnostics: names, selection, drifts.

The results are read by gyselax.diagnostics.Field (one xarray Dataset for the
whole run). This module only adds what the diagnostics need on top of it:

    VARS, get_var        Gysela-X++ dataset names (new and old outputs), with a clear
                         error if absent; Upar, temperature, parallel_momentum derived
                         when only the other moments are saved (DERIVED)
    moments              n, Gpar, Ppar, Pperp, Pipar, U, T: saved P_par, P_perp (exact)
                         or, for older outputs, P_par = P_perp = n T (A2)
    int_or_float,        -t option and time truncation, as in GAM_dynamics
    truncate_time
    species_table        mass A_s, charge Z_s, name of each species (initconfig)
    pointwise            apply a numpy formula of fsavg_quantities over the spatial
                         dims (tor1, tor2[, tor3]) of DataArrays with any other dims
    exb_velocity         V_E,theta and V_E^rho from electrostatic_potential (A1)
    poloidal_flow_geometry  V_B,theta, b_theta, j_theta, kappa per species (items 4, 5)
    isotropic_moments    Gpar, Pipar, Pperp, Ppar from density, Upar, temperature (A2,
                         older outputs only)
    common_velocity      Upar in a unit common to all species

Layout: every field is an xarray DataArray with named dimensions, in general
(time_diag, species, tor1, tor2, tor3); a 2D run has no tor3 and the
electrostatic potential has no species. Nothing here depends on the order of
the dimensions in the files.

Conventions (confirmed by the Gysela-X++ developers, November 2026; they are
the Fortran ones, see implementation_status.md):
  N1  vpar, Upar are normalised to the thermal speed of their own species,
      sqrt(T_ref/m_s): Upar_common = Upar / sqrt(A_s), kinetic energy
      vpar^2/2 + mu B.
  N2  lengths are always in rho_ref and times in 1/Omega_c,ref: the ExB and
      magnetic drifts are b x grad(.)/B in code units (drift_scale = 1, the
      default). --rhostar, --a_code, --drift_scale stay for runs in another
      length unit L (drift_scale = rho_ref/L) and for checks.
  N3  temperature is the trace of the pressure tensor in the frame moving with
      Upar: 3 n T = P_par + 2 P_perp. P_par = P_perp = n T separately is A2.

Saved moments (confirmed by the Gysela-X++ developers, December 2026), all with
d3v = 2 pi B*_par dvpar dmu:
  density_GC                   n      = int f d3v
  parallel_momentum_GC         n Upar = int f vpar d3v   (vpar per species, N1)
  parallel_pressure_GC         P_par  = int f (vpar - Upar)^2 d3v
  perpendicular_pressure_GC    P_perp = int f mu B d3v
Older outputs saved density, Upar, temperature instead.
"""
from dataclasses import dataclass

import numpy as np

import fsavg_quantities as fq
from derivatives import derivative

__all__ = ["VARS", "SPACE", "get_var", "int_or_float", "truncate_time", "time_name",
           "SpeciesInfo", "species_table", "pointwise", "exb_velocity", "isotropic_moments", "moments",
           "poloidal_flow_geometry",
           "common_velocity"]

SPACE = ("tor1", "tor2", "tor3")

#: short name -> Gysela-X++ datasets (time_diag family), newest name first
VARS = dict(
    density=("density_GC", "density"),
    parallel_momentum=("parallel_momentum_GC",),
    Ppar=("parallel_pressure_GC",),
    Pperp=("perpendicular_pressure_GC",),
    Upar=("Upar",),
    temperature=("temperature",),
    phi=("electrostatic_potential",),
    particle_flux=("particle_flux_GC_gradtor1",),
    energy_flux=("kinetic_energy_flux_GC_gradtor1",),
    momentum_flux=("parallel_momentum_flux_GC_gradtor1",),
)

#: short name -> (inputs, formula) when it is not saved but its inputs are (exact relations)
DERIVED = dict(
    Upar=(("parallel_momentum", "density"), lambda G, n: G / n),
    parallel_momentum=(("density", "Upar"), lambda n, U: n * U),
    temperature=(("Ppar", "Pperp", "density"), lambda Pa, Pp, n: (Pa + 2 * Pp) / (3 * n)),
)


# =============================================================================
# Access and selection
# =============================================================================
def saved_name(field, key):
    """The dataset saved for a short name of VARS (or a dataset name), or None."""
    return next((nm for nm in VARS.get(key, (key,)) if nm in field), None)


def has_saved(field, key):
    return saved_name(field, key) is not None


def has_var(field, key):
    """Saved, or derivable exactly from saved moments (DERIVED)."""
    if has_saved(field, key):
        return True
    return key in DERIVED and all(has_saved(field, k) for k in DERIVED[key][0])


def get_var(field, key):
    """DataArray of a short name of VARS (or a dataset name), saved or derived (DERIVED),
    with a clear error if neither."""
    name = saved_name(field, key)
    if name is not None:
        return field[name]
    if key in DERIVED and all(has_saved(field, k) for k in DERIVED[key][0]):
        inputs, formula = DERIVED[key]
        return formula(*[field[saved_name(field, k)] for k in inputs]).rename(key)
    avail = getattr(field, "time_dep_keys", sorted(getattr(field, "data_vars", {})))
    wanted = " or ".join(VARS.get(key, (key,)))
    raise KeyError(f"'{wanted}' is not saved in this run; time-dependent quantities "
                   f"available: {avail}")


def int_or_float(value):
    """Parse a string as int or float, preserving the distinction (as GAM_dynamics).

    '1'  -> int   -> interpreted as a timestep index
    '1.' -> float -> interpreted as a physical time value
    """
    import argparse
    try:
        float_value = float(value)
        int_value = int(float_value)
        return int_value if int_value == float_value and "." not in value else float_value
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid int or float") from exc


def time_name(da):
    """The time dimension of da (time_diag or time_fdistribu), or None."""
    return next((d for d in da.dims if d.startswith("time")), None)


def truncate_time(da, time=None):
    """Keep the times up to `time`, as GAM_dynamics: int -> timestep index (included),
    float -> the time closest to that value (included). None: all times."""
    tn = time_name(da)
    if time is None or tn is None:
        return da
    if isinstance(time, int):
        stop = time + 1
    else:
        stop = int(np.argmin(np.abs(da[tn].values - time))) + 1
    return da.isel({tn: slice(None, stop)})


def select_species(da, species=None):
    if species is None or "species" not in da.dims:
        return da
    return da.sel(species=list(species))


@dataclass
class SpeciesInfo:
    index: int
    name: str
    As: float
    Zs: float


def species_table(field, As=None, Zs=None):
    """{k: SpeciesInfo} from the initconfig (species, masses, charges, names).
    As, Zs: optional lists (order of the species coordinate) that override the file."""
    ks = [int(k) for k in np.atleast_1d(field["species"].values)]
    masses = np.atleast_1d(field["masses"].values) if "masses" in field else [np.nan] * len(ks)
    charges = np.atleast_1d(field["charges"].values) if "charges" in field else [np.nan] * len(ks)
    names = np.atleast_1d(field["names"].values) if "names" in field else [f"sp{k}" for k in ks]
    out = {}
    for i, k in enumerate(ks):
        a = float(As[i]) if As is not None else float(masses[i])
        z = float(Zs[i]) if Zs is not None else float(charges[i])
        nm = names[i].decode() if isinstance(names[i], bytes) else str(names[i])
        out[k] = SpeciesInfo(k, nm, a, z)
    return out


# =============================================================================
# numpy formulas on DataArrays
# =============================================================================
def pointwise(func, *das):
    """Apply a numpy point-wise formula (output with the same spatial shape) over
    the spatial dims (tor1, tor2[, tor3]), for DataArrays with any other dims.

    func receives arrays (..., Nrho, Ntheta, Nphi): a 2D run gets Nphi = 1, as the
    formulas of fsavg_quantities expect (geometry (Nrho, Ntheta) broadcasts).
    Lazy (dask) if the inputs are.
    """
    import xarray as xr
    core = [d for d in SPACE if any(d in a.dims for a in das)]
    for a in das:
        if [d for d in core if d not in a.dims]:
            raise ValueError(f"pointwise: all inputs need the dims {core}, got {a.dims}")
    das = [a.chunk({d: -1 for d in core}) if a.chunks is not None else a for a in das]
    add_phi = "tor3" not in core

    def wrapped(*arrs):
        if add_phi:
            arrs = [x[..., None] for x in arrs]
        out = np.asarray(func(*arrs), dtype=float)
        out = np.array(np.broadcast_to(out, np.broadcast_shapes(out.shape, *[x.shape for x in arrs])))
        return out[..., 0] if add_phi else out

    return xr.apply_ufunc(wrapped, *das, input_core_dims=[core] * len(das),
                          output_core_dims=[core], dask="parallelized", output_dtypes=[float])


def exb_velocity(geom, phi, method="spline", drift_scale=1.0):
    """ExB velocity from the electrostatic potential, (A1): Phi for J0.Phi, B* -> B.

        V_E,theta = sqrt(g22) (b_phi dPhi/drho - b_rho dPhi/dphi) / (Js B)
        V_E^rho   = (b_theta dPhi/dphi - b_phi dPhi/dtheta) / (Js B)

    phi : DataArray (time, tor1, tor2[, tor3]). Returns (vE_theta, vE_rho, info),
    DataArrays with the dims of phi, times drift_scale (convention N2).
    """
    dr, used = derivative(phi, "tor1", method)
    dth, _ = derivative(phi, "tor2", method, geom.Ltheta)
    dph, _ = derivative(phi, "tor3", method, geom.Lphi)
    vE_theta = pointwise(lambda a, b: drift_scale * fq.vE_etheta_from_phi(
        geom.Js, geom.B, geom.g22, geom.b_phi, a, b, b_rho=geom.b_rho), dr, dph)
    vE_rho = pointwise(lambda a, b: drift_scale * fq.vE_rho_from_phi(
        geom.Js, geom.B, geom.b_theta, geom.b_phi, a, b), dth, dph)
    return vE_theta, vE_rho, dict(method=method, radial_derivative=used, drift_scale=drift_scale)


def magnetic_drift_rho(geom, Zs, drift_scale=1.0):
    """Geometry part of the radial magnetic drift V_B^rho = [B, rho]/(Zs B^2) as a DataArray."""
    dB_dphi = geom.dB_dphi if not geom.axisymmetric else 0.0
    return geom.field(drift_scale * fq.vB_rho_from_B(geom.Js, geom.B, geom.b_theta, geom.b_phi,
                                                     geom.dB_dtheta, dB_dphi, Zs=Zs))


def poloidal_flow_geometry(geom, info, species, drift_scale=1.0):
    """Geometry of the poloidal flows of items 4 and 5, per species, as DataArrays
    (species, tor1, tor2[, tor3]), from the formula library (fsavg_quantities C.1):

        vB_theta = sqrt(g22) (b_phi dB/drho - b_rho dB/dphi) / (Zs B^2 Js)   item 4
        b_theta  = sqrt(g22) B^theta / B                                    item 5
        j_theta  = sqrt(g22) (sqrt(As)/Zs) mu0 J^theta / B^2               item 5, b* current
        kappa    = (sqrt(As)/Zs) mu0 J.b / B^2                              item 5, B* in the moments

    j_theta, kappa are None without mu0J_contra in the initconfig. vB_theta, j_theta
    and kappa are O(rho_ref/L) and carry drift_scale (1 for lengths in rho_ref, N2).
    info: {k: SpeciesInfo}; species: the species coordinate (DataArray).
    """
    import xarray as xr
    dB_dphi = 0.0 if geom.axisymmetric else geom.dB_dphi
    b_rho = 0.0 if geom.b_rho is None else geom.b_rho
    has_J = geom.mu0J_theta_contra is not None and geom.mu0J_par is not None

    def stack(func):
        return xr.concat([geom.field(func(info[int(k)])) for k in species.values], dim=species)

    out = dict(
        vB_theta=stack(lambda sp: drift_scale * fq.vB_etheta_from_B(
            geom.Js, geom.B, geom.g22, geom.b_phi, geom.dB_drho, dB_dphi, b_rho, Zs=sp.Zs)),
        b_theta=geom.field(fq.b_etheta_from_B(geom.g22, geom.B_theta_contra, geom.B)),
        j_theta=None, kappa=None)
    if has_J:
        out["j_theta"] = stack(lambda sp: drift_scale * fq.j_etheta_from_J(
            geom.g22, geom.mu0J_theta_contra, geom.B, sp.As, sp.Zs))
        out["kappa"] = stack(lambda sp: drift_scale * fq.bstar_kappa(geom.mu0J_par, geom.B, sp.As, sp.Zs))
    return out


def isotropic_moments(n, Upar, T):
    """Velocity moments from density, Upar and an isotropic temperature (N1, N3; A2).

        Gpar  = n U               (exact: int f vpar d3v)
        Ppar  = Pperp = n T       (A2 if the distribution is anisotropic)
        Pipar = n T + n U^2       (int f vpar^2 d3v, A2)
    """
    return dict(n=n, Gpar=n * Upar, Ppar=n * T, Pperp=n * T, Pipar=n * T + n * Upar ** 2)


def moments(field, select=lambda da: da):
    """GC moments of the run, with select (time truncation, species, ...) applied.

    Returns dict(n, Gpar, Ppar, Pperp, Pipar, U, T, exact):
      Gpar  = n Upar = int f vpar d3v
      Pipar = int f vpar^2 d3v = P_par + Gpar^2 / n
      T     = (P_par + 2 P_perp) / (3 n)                       (N3)
    exact = True  : P_par, P_perp saved (parallel/perpendicular_pressure_GC)
    exact = False : older outputs (density, Upar, temperature): P_par = P_perp = n T (A2)
    """
    def g(key):
        return select(get_var(field, key))

    n = g("density")
    G = g("parallel_momentum")
    if has_saved(field, "Ppar") and has_saved(field, "Pperp"):
        Ppar, Pperp = g("Ppar"), g("Pperp")
        return dict(n=n, Gpar=G, Ppar=Ppar, Pperp=Pperp, Pipar=Ppar + G ** 2 / n,
                    U=G / n, T=(Ppar + 2 * Pperp) / (3 * n), exact=True)
    U, T = G / n, g("temperature")
    m = isotropic_moments(n, U, T)
    m.update(U=U, T=T, exact=False)
    return m


def add_drift_scale_arguments(parser):
    """--drift_scale, --rhostar, --a_code: the factor of the drifts (convention N2)."""
    parser.add_argument("--drift_scale", type=float, default=None,
                        help="factor rho_ref/L of the ExB and magnetic drifts, L the length unit of\n"
                             "tor1 (convention N2): 1 if lengths are in rho_ref (default)")
    parser.add_argument("--rhostar", type=float, default=None,
                        help="the C++ input rhostar = rho_ref/a: sets drift_scale = rhostar * a_code,\n"
                             "a_code = (R_max - R_min)/2 of the grid (or --a_code)")
    parser.add_argument("--a_code", type=float, default=None,
                        help="minor radius a in the code length unit, used with --rhostar\n"
                             "(default: (R_max - R_min)/2 of the outermost grid surface)")


def drift_scale_of(args, geom):
    """drift_scale from --drift_scale, or from --rhostar (and --a_code); default 1."""
    if args.drift_scale is not None and args.rhostar is not None:
        raise ValueError("give either --drift_scale or --rhostar, not both")
    if args.rhostar is not None:
        scale = geom.drift_scale(args.rhostar, args.a_code)
        print(f"drift_scale = rhostar * a_code = {args.rhostar:g} * "
              f"{args.a_code if args.a_code is not None else geom.half_width():.6g} = {scale:.6g}")
        return scale
    return 1.0 if args.drift_scale is None else args.drift_scale


def common_velocity(Upar, As, unit="species"):
    """Upar in a unit common to all species: / sqrt(A_s) if normalised per species (N1)."""
    if unit == "species":
        return Upar / np.sqrt(As)
    if unit == "common":
        return Upar
    raise ValueError("unit must be 'species' or 'common'")
