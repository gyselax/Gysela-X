"""
Diagnostics of particle radial conservation

Usage :
        python conservation.py -i <input_dir> -ri <rmin> -rf <rmax> -ti <tstart> -tf <tend>
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from gyselax.diagnostics.Field import Field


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


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="Diagnostics for particle evolution, flux and conservation")
        setup_conservation_parser(parser)
        args = parser.parse_args()

    # Read the data file
    field_diag = Field(args.input_dir)
    tor1 = field_diag["tor1"]
    time = field_diag["time_diags"]
    species = field_diag["species"]

    # Adjust time range if necessary
    if args.tstart <= time[0]:
        args.tstart = time[1]  # discard the initial output with no flux
    if args.tend == -1.0:
        args.tend = time[-2]  # discard the last output with flux from advection beyond the saved simulation

    density_rt = np.mean(field_diag["density"], axis=3)  # poloidal average of the density
    flux_rho_rt = np.mean(field_diag["flux_rho"], axis=3)  # poloidal average of the flux_rho

    # Compute terms in conservation equation
    dndt_rt = density_rt.chunk({"time_diags": -1}).differentiate("time_diags")
    dndt_rt = dndt_rt.roll(time_diags=-1)  # correct for the diagnostic's flux being computed after Vlasov

    dflux_rhodr_rt = flux_rho_rt.differentiate("tor1")

    # Time-averaged terms
    dndt_r = np.mean(dndt_rt.sel(time_diags=slice(args.tstart, args.tend)), axis=0)
    dflux_rhodr_r = np.mean(dflux_rhodr_rt.sel(time_diags=slice(args.tstart, args.tend)), axis=0)

    # Plotting of the evolution of the terms in the conservation equation
    for i in range(len(species)):
        im = []
        fig, ax = plt.subplots(1, 2, sharey=True)

        dndt_rt_sel = dndt_rt.sel(time_diags=slice(args.tstart, args.tend), species=i, tor1=slice(args.rmin, args.rmax))
        dflux_rhodr_rt_sel = dflux_rhodr_rt.sel(
            time_diags=slice(args.tstart, args.tend), species=i, tor1=slice(args.rmin, args.rmax)
        )

        vabsmax = np.max([np.abs(dndt_rt_sel).max(), np.abs(dflux_rhodr_rt_sel).max()])

        im.append(
            ax[0].pcolormesh(
                tor1.sel(tor1=slice(args.rmin, args.rmax)),
                time.sel(time_diags=slice(args.tstart, args.tend)),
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
                time.sel(time_diags=slice(args.tstart, args.tend)),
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
    for i in range(len(species)):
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
