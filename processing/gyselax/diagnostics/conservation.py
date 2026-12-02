"""
Diagnostics of particle radial conservation

Usage :
        python conservation.py -i <input_dir> -ri <rmin> -rf <rmax> -ti <tstart> -tf <tend>
                               [--formats png pdf] [--dpi 300] [--species-labels ions electrons]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from gyselax.diagnostics.Field import Field

# Radial particle flux: name saved now, then the name of earlier outputs
PARTICLE_FLUX_NAMES = ("particle_flux_gradtor1", "particle_flux_GC_gradtor1")
DENSITY_NAMES = ("density_GC", "density")

# Figure widths for journal layouts (inches): single and double column
SINGLE_COLUMN = 3.5
DOUBLE_COLUMN = 7.2

def get_first(field_diag, names):
    """The first of `names` saved in the run."""
    for name in names:
        if name in field_diag:
            return field_diag[name]
    raise KeyError(f"None of {names} found in the run")
    
def setup_conservation_parser(parser):
    """Setup the parser for the conservation command."""
    parser.add_argument(
        "-i",
        "--input_dir",
        action="store",
        nargs="?",
        default="./",
        type=str,
        required=False,
        help="Path to the folder containing the NetCDF4 files (default : ./)",
    )
    parser.add_argument(
        "-ri",
        "--rmin",
        action="store",
        nargs="?",
        required=False,
        type=float,
        help="Minimum radial position for analysis (default : 0.05)",
        default=0.05,
    )
    parser.add_argument(
        "-rf",
        "--rmax",
        action="store",
        nargs="?",
        required=False,
        type=float,
        help="Maximum radial position for analysis (default : 0.95)",
        default=0.95,
    )
    parser.add_argument(
        "-ti",
        "--tstart",
        action="store",
        nargs="?",
        required=False,
        type=float,
        help="Starting time for analysis (default : 0)",
        default=0.0,
    )
    parser.add_argument(
        "-tf",
        "--tend",
        action="store",
        nargs="?",
        required=False,
        type=float,
        help="End time for analysis  (default : last diagnostic time)",
        default=-1.0,
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="Output formats (default : png pdf)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution of raster outputs (default : 300)",
    )
    parser.add_argument(
        "--species-labels",
        nargs="+",
        default=None,
        help="Names of the species in file order, e.g. 'ions electrons' (default : species index)",
    )


# --------------------------------------------------------------------------
# Plot style
# --------------------------------------------------------------------------
def set_publication_style():
    """Matplotlib settings for publication-quality figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "axes.grid": False,
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.formatter.use_mathtext": True,
        "axes.formatter.limits": (-3, 4),
    })


def add_grid(ax, on_image=False):
    """Major and minor grid lines; lighter on top of colour maps."""
    color = "k" if on_image else "0.6"
    alpha = 0.25 if on_image else 0.6
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, color=color, alpha=alpha)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.3, color=color, alpha=alpha * 0.5)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def save_figure(fig, stem, formats, dpi):
    for fmt in formats:
        name = f"{stem}.{fmt}"
        fig.savefig(name, dpi=dpi)
        print("Figure saved: " + name)
    plt.close(fig)


def species_label(i, labels):
    if labels is not None and int(i) < len(labels):
        return labels[int(i)]
    return f"species {int(i)}"


def get_particle_flux(field_diag):
    """Radial particle flux, whichever of PARTICLE_FLUX_NAMES is saved."""
    for name in PARTICLE_FLUX_NAMES:
        if name in field_diag:
            return field_diag[name]
    raise KeyError(f"No radial particle flux found: expected one of {PARTICLE_FLUX_NAMES}")


def poloidal_average(da):
    """Average over the angles (tor2, and tor3 in 3D), by dimension name."""
    return da.mean(dim=[d for d in ("tor2", "tor3") if d in da.dims])


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="Diagnostics for particle evolution, flux and conservation")
        setup_conservation_parser(parser)
        args = parser.parse_args()

    formats = getattr(args, "formats", ["png", "pdf"])
    dpi = getattr(args, "dpi", 300)
    labels = getattr(args, "species_labels", None)
    set_publication_style()

    # Read the data file
    field_diag = Field(args.input_dir)
    density = get_first(field_diag, DENSITY_NAMES)
    flux_rho = get_particle_flux(field_diag)
    time_name = next(d for d in density.dims if d.startswith("time"))
    tor1 = field_diag["tor1"]
    time = field_diag[time_name]
    species = field_diag["species"]

    # Adjust time range if necessary
    if args.tstart <= float(time[0]):
        args.tstart = float(time[1])  # discard the initial output with no flux
    if args.tend == -1.0:
        args.tend = float(time[-2])  # discard the last output with flux from advection beyond the saved simulation

    density_rt = poloidal_average(density)  # poloidal average of the density
    flux_rho_rt = poloidal_average(flux_rho)  # poloidal average of the radial particle flux

    # Compute terms in conservation equation
    dndt_rt = density_rt.chunk({time_name: -1}).differentiate(time_name)
    dndt_rt = dndt_rt.roll({time_name: -1})  # correct for the diagnostic's flux being computed after Vlasov

    dflux_rhodr_rt = flux_rho_rt.differentiate("tor1")

    # Time-averaged terms
    time_window = {time_name: slice(args.tstart, args.tend)}
    dndt_r = dndt_rt.sel(time_window).mean(dim=time_name)
    dflux_rhodr_r = dflux_rhodr_rt.sel(time_window).mean(dim=time_name)

    r_window = {"tor1": slice(args.rmin, args.rmax)}
    r_sel = tor1.sel(r_window)
    t_sel = time.sel(time_window)

    # ------------------------------------------------------------------
    # Figure 1: space-time maps of the two terms (shared colour scale)
    # ------------------------------------------------------------------
    for i in species.values:
        dndt_rt_sel = dndt_rt.sel(time_window).sel(species=i, **r_window).transpose(time_name, "tor1")
        dflux_rhodr_rt_sel = dflux_rhodr_rt.sel(time_window).sel(species=i, **r_window).transpose(time_name, "tor1")

        vabsmax = float(np.max([np.abs(dndt_rt_sel).max(), np.abs(dflux_rhodr_rt_sel).max()]))

        fig, ax = plt.subplots(1, 2, sharey=True, figsize=(DOUBLE_COLUMN, 3.0), constrained_layout=True)
        panels = (
            (dndt_rt_sel, r"$\partial_t \langle n \rangle_\theta$"),
            (-dflux_rhodr_rt_sel, r"$-\partial_r \langle \Gamma_r \rangle_\theta$"),
        )
        for k, (axis, (data, title)) in enumerate(zip(ax, panels)):
            im = axis.pcolormesh(
                r_sel, t_sel, data,
                cmap="RdBu_r", vmin=-vabsmax, vmax=vabsmax,
                shading="auto", rasterized=True,
            )
            axis.set_xlabel(r"$r$")
            axis.set_title(f"({'ab'[k]}) {title}", loc="left")
            add_grid(axis, on_image=True)
        ax[0].set_ylabel(r"$t$")
        cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.02, aspect=30)
        cbar.set_label("rate of change of density")
        cbar.ax.minorticks_on()
        fig.suptitle(species_label(i, labels).capitalize())

        save_figure(fig, f"fig_conservation_terms_species{int(i)}", formats, dpi)

    # ------------------------------------------------------------------
    # Figure 2: time-averaged radial profiles of the balance
    # ------------------------------------------------------------------
    for i in species.values:
        dndt = dndt_r.sel(species=i, **r_window)
        mdiv = -dflux_rhodr_r.sel(species=i, **r_window)
        residual = dndt - mdiv  # = dndt + d(flux)/dr

        fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COLUMN, 2.6), constrained_layout=True)
        ax.axhline(0.0, color="0.4", linewidth=0.6)
        ax.plot(r_sel, dndt, color="C0", linestyle="-",
                label=r"$\partial_t \langle n \rangle_\theta$")
        ax.plot(r_sel, mdiv, color="C3", linestyle="--",
                label=r"$-\partial_r \langle \Gamma_r \rangle_\theta$")
        ax.plot(r_sel, residual, color="k", linestyle="-.", linewidth=1.0,
                label=r"$\partial_t \langle n \rangle_\theta + \partial_r \langle \Gamma_r \rangle_\theta$")
        ax.set_xlabel(r"$r$")
        ax.set_ylabel("time-averaged rate")
        ax.set_xlim(float(r_sel.min()), float(r_sel.max()))
        add_grid(ax)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=2,
                  handlelength=2.2, columnspacing=1.2)
        ax.set_title(
            r"%s, $t \in [%.4g,\,%.4g]$" % (species_label(i, labels).capitalize(), args.tstart, args.tend),
            loc="right", pad=10, fontsize=8)

        save_figure(fig, f"fig_conservation_time_averaged_species{int(i)}", formats, dpi)


if __name__ == "__main__":
    main()