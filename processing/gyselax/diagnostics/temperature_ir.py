"""Diagnostic: the temperature Tir of the old post-processing, from Gysela-X++ fields.

The Fortran post-processing used Tir = stress_FSavg / dens_FSavg with
stress = c_P <int J0.f (vpar^2/2 + mu B) d3v>, c_P = 1/(1/2 + ipow)
(gc_moments_tex, Section 16.2). From the Gysela-X++ GC moments (J0 -> 1):

    Pipar = P_par + (n Upar)^2/n,   Pperp = P_perp (ipow = 1; 0 for ipow = 0)
    Tir   = c_P <Pipar/2 + Pperp> / <n>        (fsavg_temperature_ir)
          = <n T>/<n> + <n Upar^2>/(3 <n>)     for ipow = 1, 3 n T = P_par + 2 P_perp

with P_par, P_perp saved (parallel/perpendicular_pressure_GC); older outputs
save temperature only, and then P_par = P_perp = n T (exact for ipow = 1, A2
for ipow = 0).

and it is compared with the two simpler averages of the temperature T:

    <T>          plain flux-surface average
    <n T>/<n>    density-weighted (the temperature of the pressure <n T>)

Tir - <n T>/<n> is the flow part; <T> - <n T>/<n> measures the poloidal
correlation of n and T. temperature_equil (initconfig) is shown as reference.

Output: temperature_ir_t<time>.nc and fig_temperature_ir_t<time>.png

    python temperature_ir.py -i SIMDIR
    python temperature_ir.py -i SIMDIR -t 100 -s 0 --radius 0.5
"""
import argparse
import os

import numpy as np
import xarray as xr

from gyselax.diagnostics.Field import Field

import fields_X as fx
import fsavg_quantities as fq
import plot_X as px
from geometry_X import GeometryX


def compute_temperatures(field, geom, time=None, species=None, ipow=1):
    """Dataset of profiles (time, species, tor1): T_fs, T_n, Tir, flow_part (, T_equil)."""
    def var(da):
        return fx.select_species(fx.truncate_time(da, time), species)

    m = fx.moments(field, var)
    n, T = m["n"], m["T"]
    fs = geom.fs_average
    n_fs = fs(n)
    Pperp = m["Pperp"] if ipow == 1 else 0 * n
    out = dict(T_fs=fs(T), T_n=fs((m["Ppar"] + 2 * m["Pperp"]) / 3) / n_fs,
               Tir=fq.pressure_coeff(ipow) * fs(0.5 * m["Pipar"] + Pperp) / n_fs)
    out["flow_part"] = out["Tir"] - out["T_n"]
    if "temperature_equil" in field:
        out["T_equil"] = fx.select_species(geom.fs_average(field["temperature_equil"]), species)
    ds = xr.Dataset(out).compute()
    ds = ds.transpose(*[d for d in ("time_diag", "species", "tor1") if d in ds.dims])
    ds.attrs.update(ipow=ipow, Tir="c_P <Pipar/2 + Pperp>/<n>, Pipar = P_par + n Upar^2",
                    pressures="saved P_par, P_perp (exact)" if m["exact"] else "P_par = P_perp = n T",
                    conventions="N1 (Upar per species), N3 (3 n T = P_par + 2 P_perp), J0 -> 1")
    return ds


def print_table(ds, species_info):
    tn = fx.time_name(ds["Tir"])
    t = float(ds[tn].values[-1])
    last = ds.isel({tn: -1})
    print(f"\nTemperatures at t = {t:g}   (max over tor1 of |difference| / max |Tir|)")
    for k in last["species"].values:
        s = last.sel(species=k)
        scale = float(np.abs(s["Tir"]).max())
        name = species_info[int(k)].name if int(k) in species_info else ""
        print(f"  sp{k} {name:<10s} max Tir {scale:.4e}   Tir - <nT>/<n> (flow) "
              f"{float(np.abs(s['flow_part']).max()) / scale:.2e}   <T> - <nT>/<n> "
              f"{float(np.abs(s['T_fs'] - s['T_n']).max()) / scale:.2e}"
              + (f"   Tir - T_equil {float(np.abs(s['Tir'] - s['T_equil']).max()) / scale:.2e}"
                 if "T_equil" in s else ""))


def plot_temperatures(ds, species_info, output_dir, radius=None, minor_radius=None):
    tn = fx.time_name(ds["Tir"])
    t = ds[tn].values
    x, xlabel = px.radial_axis(ds["tor1"].values, minor_radius)
    ir = (int(np.argmin(np.abs(ds["tor1"].values - radius))) if radius is not None
          else ds.sizes["tor1"] // 2)
    curves = [("Tir", "Tir (old definition)"), ("T_n", r"$\langle nT\rangle/\langle n\rangle$"),
              ("T_fs", r"$\langle T\rangle$"), ("T_equil", "temperature_equil")]
    ks = ds["species"].values
    fig, axes = px.panel_grid(2 * len(ks), ncol=2, w=5.6, h=3.8)
    for row, k in enumerate(ks):
        s = ds.sel(species=k)
        name = species_info[int(k)].name if int(k) in species_info else ""
        for i, (v, lab) in enumerate(curves):
            if v in s:
                y = s[v].isel({tn: -1}).values if tn in s[v].dims else s[v].values
                axes[2 * row].plot(x, y, label=lab, **px.style(i))
                if tn in s[v].dims:
                    axes[2 * row + 1].plot(t, s[v].isel(tor1=ir).values, label=lab, **px.style(i))
        px.finish(axes[2 * row], xlabel, f"sp{k} {name}, t = {t[-1]:g}")
        px.finish(axes[2 * row + 1], "time", f"sp{k} {name}, tor1 = {ds['tor1'].values[ir]:.4g}")
    px.save(fig, output_dir, f"fig_temperature_ir_t{t[-1]:g}.png",
            f"Diag-post-process: temperatures (ipow = {ds.attrs['ipow']})")


def setup_temperature_ir_parser(parser):
    """Setup the parser for the temperature command."""
    parser.add_argument("-i", "--path", required=True, type=str,
                        help="Path to the directory containing the simulation's results.")
    parser.add_argument("-t", "--time", required=False, type=fx.int_or_float, default=None,
                        help="Last time kept (e.g. '1' -> int -> timestep, '1.' or '1.0' -> float -> time).")
    parser.add_argument("-o", "--output", action="store", nargs="?", default=None, type=str,
                        required=False, help="output directory (default: simulation folder)")
    parser.add_argument("-s", "--species", type=int, nargs="+", default=None,
                        help="species indices (default: all)")
    parser.add_argument("--ipow", type=int, default=1, help="1: 5D run (default), 0: 4D run")
    parser.add_argument("--radius", type=float, default=None,
                        help="tor1 value of the time traces (default: middle grid point)")
    parser.add_argument("--minor_radius", type=float, default=None,
                        help="plot against tor1 / minor_radius")


def main(args=None):
    """Temperature Tir of the old post-processing, from Gysela-X++ fields."""
    if args is None:
        parser = argparse.ArgumentParser(description=main.__doc__,
                                         formatter_class=argparse.RawTextHelpFormatter)
        setup_temperature_ir_parser(parser)
        args = parser.parse_args()

    field_diag = Field(args.path)
    geom = GeometryX(field_diag)
    species_info = fx.species_table(field_diag)
    output_dir = args.output if args.output else args.path
    os.makedirs(output_dir, exist_ok=True)

    ds = compute_temperatures(field_diag, geom, args.time, args.species, args.ipow)
    print_table(ds, species_info)
    t = float(ds[fx.time_name(ds["Tir"])].values[-1])
    path = os.path.join(output_dir, f"temperature_ir_t{t:g}.nc")
    ds.to_netcdf(path)
    print("Profiles saved: " + path)
    plot_temperatures(ds, species_info, output_dir, args.radius, args.minor_radius)
    return ds


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}")
