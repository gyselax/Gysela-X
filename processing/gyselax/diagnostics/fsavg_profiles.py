"""Diagnostic: flux-surface-averaged radial profiles of a Gysela-X++ run.

For every species and every saved time (time_diag), the flux-surface average

    <A>_FS(tor1) = sum_{theta,phi} A Js dtheta dphi / int Js dtheta dphi

of the quantities below, with Js = sqrt(det g_ij) from GyselaX_initconfig.nc.
Works for 3D runs (species, tor1, tor2, tor3) and for 2D runs (no tor3).

  From the saved fields (exact):
    density             <n>                                   item 1
    parallel_flux       <n Upar>        (= int f vpar d3v)
    Upar_eff            <n Upar>/<n>
    pressure            <n T>
    temperature         <n T>/<n>
    Tir                 <n T>/<n> + <n Upar^2>/(3<n>)         old post-processing T (N1, N3)
    particle_flux_GC    <particle_flux_GC_gradtor1>           items 11 + 13 (all drifts)
    energy_flux_GC      <kinetic_energy_flux_GC_gradtor1>     items 21 + 23 + 24 + 26
    momentum_flux_GC    <parallel_momentum_flux_GC_gradtor1>
    V_GC_eff            <particle_flux_GC>/<n>
    phi_zonal           <Phi>                                 (no species)
  From the electrostatic potential, ExB drift (A1: Phi for J0.Phi, B* -> B; N2):
    nvpol_vE            <n V_E,theta>                         item 2
    nvpol_vEn0          <n <V_E,theta>_phi>                   item 3
    Gamma_vE_r          <n V_E^rho>                           item 11, moment route
    Gamma_vEn0_r        <n <V_E^rho>_phi>                     item 12
    vE_r                <V_E^rho>
    vE_r_eff            <n V_E^rho>/<n>

Quantities whose inputs are not saved are skipped (listed in the output).

Output, in the output directory:
    fsavg_profiles.nc                       all profiles, dims (time_diag, species, tor1)
    fig_fsavg_profiles_t<time>.png          profiles at the last selected time
    fig_fsavg_time_traces_t<time>.png       time traces at --radius (default mid-radius)

    python fsavg_profiles.py -i SIMDIR
    python fsavg_profiles.py -i SIMDIR -t 12 -s 0 -o ./figs      # up to timestep 12, species 0
    python fsavg_profiles.py -i SIMDIR -t 300.                   # up to the time closest to 300
    python fsavg_profiles.py -i SIMDIR --rhostar 0.00625         # lengths not in rho_ref (N2)
"""
import argparse
import os

import numpy as np
import xarray as xr

from gyselax.diagnostics.Field import Field

import fields_X as fx
import plot_X as px
from derivatives import DERIVATIVE_METHODS
from geometry_X import GeometryX

#: name -> (label, definition, source)
QUANTITIES = {
    "density":          ("<n>", "<n>_FS", "density"),
    "parallel_flux":    ("<n Upar>", "<n Upar>_FS = <int f vpar d3v>_FS", "density, Upar"),
    "Upar_eff":         ("<n Upar>/<n>", "<n Upar>_FS / <n>_FS", "density, Upar"),
    "pressure":         ("<n T>", "<n T>_FS", "density, temperature"),
    "temperature":      ("<n T>/<n>", "<n T>_FS / <n>_FS", "density, temperature"),
    "Tir":              ("Tir", "<n T>_FS/<n>_FS + <n Upar^2>_FS/(3 <n>_FS)  (N1, N3)",
                         "density, Upar, temperature"),
    "particle_flux_GC": ("<Gamma_GC>", "<particle_flux_GC_gradtor1>_FS", "particle_flux_GC_gradtor1"),
    "energy_flux_GC":   ("<Q_GC>", "<kinetic_energy_flux_GC_gradtor1>_FS", "kinetic_energy_flux_GC_gradtor1"),
    "momentum_flux_GC": ("<Pi_GC>", "<parallel_momentum_flux_GC_gradtor1>_FS",
                         "parallel_momentum_flux_GC_gradtor1"),
    "V_GC_eff":         ("<Gamma_GC>/<n>", "<particle_flux_GC>_FS / <n>_FS", "particle_flux_GC_gradtor1, density"),
    "phi_zonal":        ("<Phi>", "<electrostatic_potential>_FS", "electrostatic_potential"),
    "nvpol_vE":         ("<n V_E,theta>", "item 2, <n V_E,theta>_FS (A1, N2)", "density, electrostatic_potential"),
    "nvpol_vEn0":       ("<n <V_E,theta>_phi>", "item 3 (A1, N2)", "density, electrostatic_potential"),
    "Gamma_vE_r":       ("<n V_E^rho>", "item 11 moment route, <n V_E^rho>_FS (A1, N2)",
                         "density, electrostatic_potential"),
    "Gamma_vEn0_r":     ("<n <V_E^rho>_phi>", "item 12 (A1, N2)", "density, electrostatic_potential"),
    "vE_r":             ("<V_E^rho>", "<V_E^rho>_FS (A1, N2)", "electrostatic_potential"),
    "vE_r_eff":         ("<n V_E^rho>/<n>", "<n V_E^rho>_FS / <n>_FS (A1, N2)", "density, electrostatic_potential"),
}


def compute_profiles(field, geom, time=None, species=None, method="spline", drift_scale=1.0):
    """xarray Dataset of the flux-surface-averaged profiles (lazy until .compute()).

    time    : -t option (int timestep index or float time), as GAM_dynamics
    species : list of species indices, or None for all
    Returns (dataset, skipped) with skipped = {quantity: missing datasets}.
    """
    have = {k: fx.has_var(field, k) for k in fx.VARS}

    def var(key):
        return fx.select_species(fx.truncate_time(fx.get_var(field, key), time), species)

    fs = geom.fs_average
    out, skipped = {}, {}
    if have["density"]:
        n = var("density")
        n_fs = fs(n)
        out["density"] = n_fs
        if have["Upar"]:
            U = var("Upar")
            out["parallel_flux"] = fs(n * U)
            out["Upar_eff"] = out["parallel_flux"] / n_fs
        if have["temperature"]:
            T = var("temperature")
            out["pressure"] = fs(n * T)
            out["temperature"] = out["pressure"] / n_fs
            if have["Upar"]:
                out["Tir"] = out["temperature"] + fs(n * U ** 2) / (3 * n_fs)
    for key, flux in (("particle_flux_GC", "particle_flux"), ("energy_flux_GC", "energy_flux"),
                      ("momentum_flux_GC", "momentum_flux")):
        if have[flux]:
            out[key] = fs(var(flux))
    if "particle_flux_GC" in out and "density" in out:
        out["V_GC_eff"] = out["particle_flux_GC"] / out["density"]
    if have["phi"]:
        phi = fx.truncate_time(fx.get_var(field, "phi"), time)
        out["phi_zonal"] = fs(phi)
        vE_theta, vE_rho, info = fx.exb_velocity(geom, phi, method, drift_scale)
        out["vE_r"] = fs(vE_rho)
        if have["density"]:
            out["nvpol_vE"] = fs(n * vE_theta)
            out["nvpol_vEn0"] = fs(n * geom.phi_average(vE_theta))
            out["Gamma_vE_r"] = fs(n * vE_rho)
            out["Gamma_vEn0_r"] = fs(n * geom.phi_average(vE_rho))
            out["vE_r_eff"] = out["Gamma_vE_r"] / n_fs
    for q, (_, _, source) in QUANTITIES.items():
        if q not in out:
            skipped[q] = [s for s in source.split(", ") if s not in field]
    ds = xr.Dataset({q: out[q] for q in QUANTITIES if q in out})
    ds = ds.transpose(*[d for d in ("time_diag", "species", "tor1") if d in ds.dims])
    for q in ds.data_vars:
        label, definition, source = QUANTITIES[q]
        ds[q].attrs.update(label=label, definition=definition, source=source)
    ds.attrs.update(description="Flux-surface-averaged profiles of a Gysela-X++ run",
                    average="sum_{theta,phi} A Js dtheta dphi / sum Js dtheta dphi, Js = sqrt(det g_ij)",
                    derivative_method=method, drift_scale=drift_scale,
                    conventions="A1: Phi for J0.Phi, B* -> B in ExB items; N1: Upar per-species units; "
                                "N2: drift_scale; N3: isotropic temperature in the frame of Upar")
    return ds, skipped


def plot_profiles(ds, species_info, output_dir, radius=None, minor_radius=None):
    """Profiles at the last time, and time traces at one radius."""
    tn = next(d for d in ds.dims if d.startswith("time"))
    t_final = float(ds[tn].values[-1])
    x, xlabel = px.radial_axis(ds["tor1"].values, minor_radius)
    ir = (int(np.argmin(np.abs(ds["tor1"].values - radius))) if radius is not None
          else ds.sizes["tor1"] // 2)
    names = list(ds.data_vars)

    def curves(q, select):
        da = ds[q].isel(select)
        if "species" not in da.dims:
            return [(da.values, "all species")]
        return [(da.sel(species=k).values,
                 f"sp{k} {species_info[k].name}" if k in species_info else f"sp{k}")
                for k in da["species"].values]

    fig, axes = px.panel_grid(len(names))
    for ax, q in zip(axes, names):
        for i, (y, lab) in enumerate(curves(q, {tn: -1})):
            ax.plot(x, y, label=lab, **px.style(i))
        px.finish(ax, xlabel, ds[q].attrs["label"], legend=(q == names[0]))
    px.save(fig, output_dir, f"fig_fsavg_profiles_t{t_final:g}.png",
            f"Diag-post-process: flux-surface profiles at t = {t_final:g}")

    fig, axes = px.panel_grid(len(names))
    t = ds[tn].values
    for ax, q in zip(axes, names):
        for i, (y, lab) in enumerate(curves(q, {"tor1": ir})):
            st = px.style(i)
            if t.size < 3:                       # one or two times: a line alone is invisible
                st.update(marker="o", ms=6, markevery=1)
            ax.plot(t, y, label=lab, **st)
        # for i, (y, lab) in enumerate(curves(q, {"tor1": ir})):
        #     ax.plot(t, y, label=lab, **px.style(i))
        px.finish(ax, "time", ds[q].attrs["label"], legend=(q == names[0]))
    px.save(fig, output_dir, f"fig_fsavg_time_traces_t{t_final:g}.png",
            f"Diag-post-process: flux-surface averages at tor1 = {ds['tor1'].values[ir]:.4g}")


def setup_fsavg_profiles_parser(parser):
    """Setup the parser for the flux-surface-profiles command."""
    parser.add_argument("-i", "--path", required=True, type=str,
                        help="Path to the directory containing the simulation's results.")
    parser.add_argument("-t", "--time", required=False, type=fx.int_or_float, default=None,
                        help="Last time kept (e.g. '1' -> int -> timestep, '1.' or '1.0' -> float -> time).")
    parser.add_argument("-o", "--output", action="store", nargs="?", default=None, type=str,
                        required=False, help="output directory (default: simulation folder)")
    parser.add_argument("-s", "--species", type=int, nargs="+", default=None,
                        help="species indices (default: all)")
    parser.add_argument("--method", default="spline", choices=DERIVATIVE_METHODS,
                        help="derivatives of Phi and |B| (default: spline)")
    fx.add_drift_scale_arguments(parser)
    parser.add_argument("--radius", type=float, default=None,
                        help="tor1 value of the time traces (default: middle grid point)")
    parser.add_argument("--minor_radius", type=float, default=None,
                        help="plot against tor1 / minor_radius")
    parser.add_argument("--no_check", action="store_true", help="skip the geometry checks")


def main(args=None):
    """Flux-surface-averaged radial profiles of a Gysela-X++ run."""
    if args is None:
        parser = argparse.ArgumentParser(description=main.__doc__,
                                         formatter_class=argparse.RawTextHelpFormatter)
        setup_fsavg_profiles_parser(parser)
        args = parser.parse_args()

    # Read the data files
    field_diag = Field(args.path)
    geom = GeometryX(field_diag, method=args.method)
    print(geom.summary())
    if not args.no_check:
        geom.print_check()
    species_info = fx.species_table(field_diag)

    # Set the output dir
    output_dir = args.output if args.output else args.path
    os.makedirs(output_dir, exist_ok=True)

    ds, skipped = compute_profiles(field_diag, geom, args.time, args.species,
                                   args.method, fx.drift_scale_of(args, geom))
    ds = ds.compute()
    ds = ds.assign_coords(species_name=("species", [species_info[int(k)].name
                                                    for k in ds["species"].values]))
    for q, miss in skipped.items():
        print(f"  skipped {q}: needs {', '.join(miss) or 'its inputs'}")
    path = os.path.join(output_dir, "fsavg_profiles.nc")
    ds.to_netcdf(path)
    print("Profiles saved: " + path)
    plot_profiles(ds, species_info, output_dir, args.radius, args.minor_radius)
    return ds


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}")
