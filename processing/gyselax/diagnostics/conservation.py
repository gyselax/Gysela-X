"""
Diagnostics of particle radial conservation

Usage :
        python conservation.py -i <input_dir> -ri <rmin> -rf <rmax> -ti <tstart> -tf <tend>
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from gyselax.diagnostics.Field import Field

# Radial particle flux: name saved now, then the name of earlier outputs
PARTICLE_FLUX_NAMES = ("particle_flux_gradtor1", "particle_flux_GC_gradtor1")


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

    # Read the data file
    field_diag = Field(args.input_dir)
    density = field_diag["density"]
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

    # Plotting of the evolution of the terms in the conservation equation
    for i in species.values:
        im = []
        fig, ax = plt.subplots(1, 2, sharey=True)

        dndt_rt_sel = dndt_rt.sel(time_window).sel(species=i, tor1=slice(args.rmin, args.rmax))
        dflux_rhodr_rt_sel = dflux_rhodr_rt.sel(time_window).sel(species=i, tor1=slice(args.rmin, args.rmax))
        dndt_rt_sel = dndt_rt_sel.transpose(time_name, "tor1")
        dflux_rhodr_rt_sel = dflux_rhodr_rt_sel.transpose(time_name, "tor1")

        vabsmax = float(np.max([np.abs(dndt_rt_sel).max(), np.abs(dflux_rhodr_rt_sel).max()]))

        im.append(
            ax[0].pcolormesh(
                tor1.sel(tor1=slice(args.rmin, args.rmax)),
                time.sel(time_window),
                dndt_rt_sel,
                cmap="RdBu",
                vmin=-vabsmax,
                vmax=vabsmax,
            )
        )
        ax[0].set_xlabel("$r$")
        ax[0].set_ylabel("time")
        ax[0].set_title(r"$\partial_t <n>_\theta$")

        im.append(
            ax[1].pcolormesh(
                tor1.sel(tor1=slice(args.rmin, args.rmax)),
                time.sel(time_window),
                -dflux_rhodr_rt_sel,
                cmap="RdBu",
                vmin=-vabsmax,
                vmax=vabsmax,
            )
        )
        ax[1].set_xlabel("$r$")
        ax[1].set_title(r"$-\partial_r <\Gamma>_\theta$")

        fig.suptitle("Species " + str(i))

        # Adjust layout
        plt.tight_layout()
        fig.colorbar(im[0], ax=ax, orientation="vertical")
        fig_name = "fig_conservation_terms_species" + str(i) + ".png"
        fig.savefig(fig_name)
        print("Figure saved: " + fig_name)

    # Plotting of the time-averaged terms in the conservation equation
    for i in species.values:
        fig, ax = plt.subplots(1, 1)
        ax.plot(
            tor1.sel(tor1=slice(args.rmin, args.rmax)),
            dndt_r.sel(species=i, tor1=slice(args.rmin, args.rmax)),
            label=r"$\partial_t <n>_\theta$",
        )
        ax.plot(
            tor1.sel(tor1=slice(args.rmin, args.rmax)),
            -dflux_rhodr_r.sel(species=i, tor1=slice(args.rmin, args.rmax)),
            label=r"$-\partial_\rho <\Gamma>_\theta$",
        )
        ax.plot(
            tor1.sel(tor1=slice(args.rmin, args.rmax)),
            dndt_r.sel(species=i, tor1=slice(args.rmin, args.rmax))
            + dflux_rhodr_r.sel(species=i, tor1=slice(args.rmin, args.rmax)),
            label=r"$\partial_t <n>_\theta + \partial_\rho <\Gamma>_\theta$",
        )
        ax.set_xlabel("$r$")
        ax.legend()
        ax.set_title("Species " + str(i))

        # Adjust layout
        plt.tight_layout()
        fig_name = "fig_conservation_time_averaged_species" + str(i) + ".png"
        fig.savefig(fig_name)
        print("Figure saved: " + fig_name)


if __name__ == "__main__":

    main()
