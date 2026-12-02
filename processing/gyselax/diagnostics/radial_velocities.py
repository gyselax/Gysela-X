"""Diagnostic: radial guiding-centre velocity of each species, saved vs rebuilt.

Gysela-X++ saves the radial particle flux of all guiding-centre drifts,
particle_flux_GC_gradtor1 = int f v_GC.grad(tor1) d3v. This diagnostic compares

  exact (saved)      V_GC,eff = <Gamma_GC>/<n>,   field average <Gamma_GC / n>
with its parts rebuilt from the fluid fields:
  ExB (A1)           V_E^rho   = (b_theta dPhi/dphi - b_phi dPhi/dtheta)/(Js B)
                     from electrostatic_potential (derivatives computed here)
  magnetic (A1)      V_D^rho   = [ (Pipar + Pperp) V_B^rho ] / n,
                     V_B^rho   = (b_theta dB/dphi - b_phi dB/dtheta)/(Zs B^2 Js),
                     Pipar = P_par + (n Upar)^2/n, P_par, P_perp saved (exact);
                     older outputs: Pipar + Pperp = 2 n T + n Upar^2 (A2)
  sum                V_E + V_D

as effective velocities <n V>/<n> and as field averages <V>. The sum should
follow the saved total up to (A1) (J0 -> 1, B* -> B), and (A2) for older
outputs without saved pressures; a constant factor or a sign would show a
convention not followed (drift_scale, Js orientation), and is printed.

Output, in the output directory:
    radial_velocities_t<time>.nc          the profiles
    fig_radial_velocities_sp<k>_t<time>.png

    python radial_velocities.py -i SIMDIR                 # last time, all species
    python radial_velocities.py -i SIMDIR -t 300. -s 0    # up to t = 300, species 0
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


def compute_velocities(field, geom, time=None, species=None, method="spline", drift_scale=1.0,
                       magnetic=True, species_info=None):
    """Profiles (species, tor1) at one time (the last kept by -t). Returns (Dataset, time)."""
    def last(da):
        da = fx.select_species(fx.truncate_time(da, time), species)
        return da.isel({fx.time_name(da): -1})

    def at(key):
        return last(fx.get_var(field, key))

    n = at("density")
    fs = geom.fs_average
    n_fs = fs(n)
    out = {}
    if fx.has_var(field, "particle_flux"):
        G = at("particle_flux")
        out["V_GC_eff"] = fs(G) / n_fs
        out["V_GC_field"] = fs(G / n)
    if fx.has_var(field, "phi"):
        _, vE_rho, _ = fx.exb_velocity(geom, at("phi"), method, drift_scale)
        out["V_E_eff"] = fs(n * vE_rho) / n_fs
        out["V_E_field"] = fs(vE_rho)
    exact = False
    if magnetic and fx.has_var(field, "temperature") and fx.has_var(field, "parallel_momentum"):
        info = species_info or fx.species_table(field)
        m = fx.moments(field, last)
        exact = m["exact"]
        vB = xr.concat([fx.magnetic_drift_rho(geom, info[int(k)].Zs, drift_scale)
                        for k in n["species"].values], dim=n["species"])
        flux_D = (m["Pipar"] + m["Pperp"]) * vB
        out["V_D_eff"] = fs(flux_D) / n_fs
        out["V_D_field"] = fs(flux_D / n)
    if "V_E_eff" in out and "V_D_eff" in out:
        out["V_ED_eff"] = out["V_E_eff"] + out["V_D_eff"]
        out["V_ED_field"] = out["V_E_field"] + out["V_D_field"]
    ds = xr.Dataset(out).compute()
    ds = ds.transpose(*[d for d in ("species", "tor1") if d in ds.dims])
    tn = fx.time_name(fx.truncate_time(fx.get_var(field, "density"), time))
    t = float(fx.truncate_time(fx.get_var(field, "density"), time)[tn].values[-1])
    ds.attrs.update(time=t, derivative_method=method, drift_scale=drift_scale,
                    pressures="saved P_par, P_perp (exact)" if exact else "P_par = P_perp = n T (A2)",
                    conventions="A1 (J0 -> 1, B* -> B); N1-N4 confirmed")
    return ds, t


def rel(a, b):
    scale = np.nanmax(np.abs(b))
    return float(np.nanmax(np.abs(a - b)) / scale) if scale > 0 else np.nan


def print_table(ds, species_info):
    print(f"\nRadial velocities at t = {ds.attrs['time']:g}   (max |.| over tor1)")
    for k in ds["species"].values:
        s = ds.sel(species=k)
        name = species_info[int(k)].name if int(k) in species_info else ""
        print(f"  sp{k} {name}")
        for kind in ("eff", "field"):
            row = "    " + ("<n V>/<n>" if kind == "eff" else "<V>      ")
            for part in ("GC", "E", "D", "ED"):
                v = f"V_{part}_{kind}"
                if v in s:
                    row += f"   {part}: {np.nanmax(np.abs(s[v].values)):.3e}"
            if f"V_GC_{kind}" in s and f"V_ED_{kind}" in s:
                a, b = s[f"V_ED_{kind}"].values, s[f"V_GC_{kind}"].values
                ratio = np.dot(a, b) / np.dot(b, b) if np.dot(b, b) > 0 else np.nan
                row += f"   rel. diff (E+D vs GC) {rel(a, b):.2e}   best ratio {ratio:.3g}"
            print(row)
    a2 = " and A2 (isotropic T)" if "A2" in ds.attrs.get("pressures", "") else ""
    print(f"  pressures in V_D: {ds.attrs.get('pressures', '')}\n"
          f"  best ratio = (V_E+V_D).V_GC / |V_GC|^2: 1 up to A1 (Phi for J0.Phi){a2};\n"
          "  a constant other value or a negative one means that the files do not follow\n"
          "  the conventions (drift_scale, Js orientation).")


def plot_velocities(ds, species_info, output_dir, minor_radius=None):
    x, xlabel = px.radial_axis(ds["tor1"].values, minor_radius)
    lines = [("GC", "saved total (particle_flux_GC)"), ("E", "ExB from Phi (A1)"),
             ("D", "magnetic drift from moments"), ("ED", "ExB + magnetic")]
    order = {"GC": 0, "ED": 1, "E": 3, "D": 2}
    for k in ds["species"].values:
        s = ds.sel(species=k)
        fig, axes = px.panel_grid(2, ncol=2, w=5.6, h=4.2)
        for ax, kind, title in ((axes[0], "eff", r"effective $\langle n V^\rho\rangle/\langle n\rangle$"),
                                (axes[1], "field", r"field average $\langle V^\rho\rangle$")):
            for part, lab in lines:
                v = f"V_{part}_{kind}"
                if v in s:
                    ax.plot(x, s[v].values, label=lab, **px.style(order[part]))
            ax.axhline(0, color="0.6", lw=0.8)
            right = (f"rel. diff {rel(s[f'V_ED_{kind}'].values, s[f'V_GC_{kind}'].values):.1e}"
                     if f"V_ED_{kind}" in s and f"V_GC_{kind}" in s else None)
            px.finish(ax, xlabel, title, right)
        name = species_info[int(k)].name if int(k) in species_info else ""
        px.save(fig, output_dir, f"fig_radial_velocities_sp{k}_t{ds.attrs['time']:g}.png",
                f"Diag-post-process: radial GC velocity, sp{k} {name}, t = {ds.attrs['time']:g}")


def setup_radial_velocities_parser(parser):
    """Setup the parser for the radial-velocities command."""
    parser.add_argument("-i", "--path", required=True, type=str,
                        help="Path to the directory containing the simulation's results.")
    parser.add_argument("-t", "--time", required=False, type=fx.int_or_float, default=None,
                        help="Time value (e.g. '1' -> int -> timestep, '1.' or '1.0' -> float -> time).")
    parser.add_argument("-o", "--output", action="store", nargs="?", default=None, type=str,
                        required=False, help="output directory (default: simulation folder)")
    parser.add_argument("-s", "--species", type=int, nargs="+", default=None,
                        help="species indices (default: all)")
    parser.add_argument("--method", default="spline", choices=DERIVATIVE_METHODS,
                        help="derivatives of Phi and |B| (default: spline)")
    fx.add_drift_scale_arguments(parser)
    parser.add_argument("--no_magnetic", action="store_true",
                        help="do not rebuild the magnetic-drift part")
    parser.add_argument("--Zs", type=float, nargs="+", default=None,
                        help="charges of the species (default: 'charges' of the initconfig)")
    parser.add_argument("--minor_radius", type=float, default=None,
                        help="plot against tor1 / minor_radius")


def main(args=None):
    """Radial guiding-centre velocity: saved total vs ExB + magnetic drift."""
    if args is None:
        parser = argparse.ArgumentParser(description=main.__doc__,
                                         formatter_class=argparse.RawTextHelpFormatter)
        setup_radial_velocities_parser(parser)
        args = parser.parse_args()

    field_diag = Field(args.path)
    geom = GeometryX(field_diag, method=args.method)
    species_info = fx.species_table(field_diag, Zs=args.Zs)
    drift_scale = fx.drift_scale_of(args, geom)

    output_dir = args.output if args.output else args.path
    os.makedirs(output_dir, exist_ok=True)

    ds, t = compute_velocities(field_diag, geom, args.time, args.species, args.method,
                               drift_scale, not args.no_magnetic, species_info)
    print_table(ds, species_info)
    path = os.path.join(output_dir, f"radial_velocities_t{t:g}.nc")
    ds.to_netcdf(path)
    print("Profiles saved: " + path)
    plot_velocities(ds, species_info, output_dir, args.minor_radius)
    return ds


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}")
