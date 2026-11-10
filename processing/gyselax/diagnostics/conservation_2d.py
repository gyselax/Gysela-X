"""
Diagnostics of particle conservation in the 2D poloidal plane (R,Z)

Usage :
        python conservation_2d.py -i <input_dir> -ri <rmin> -rf <rmax> -ti <tstart> -tf <tend>
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

from gyselax.diagnostics.Field import Field


def setup_conservation_2d_parser(parser):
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
        parser = argparse.ArgumentParser(
            description="Diagnostics for particle evolution, flux and conservation in the 2D poloidal plane (R,Z)"
        )
        setup_conservation_2d_parser(parser)
        args = parser.parse_args()

    # Read the data file
    field_diag = Field(args.input_dir)
    R_coord = field_diag["R_coord"].sel(tor1=slice(args.rmin, args.rmax))
    Z_coord = field_diag["Z_coord"].sel(tor1=slice(args.rmin, args.rmax))
    time = field_diag["time_diags"]
    species = field_diag["species"]

    tor2_pad_width = 2
    metric_det = (
        field_diag["CovariantMetricTensor_11"]
        * field_diag["CovariantMetricTensor_22"]
        * field_diag["CovariantMetricTensor_33"]
        - field_diag["CovariantMetricTensor_12"]
        * field_diag["CovariantMetricTensor_21"]
        * field_diag["CovariantMetricTensor_33"]
    )
    Jacobian = np.sqrt(metric_det).sel(tor1=slice(args.rmin, args.rmax))
    # CovMetric = field_diag['CovariantMetricTensor'].sel(tor1=slice(args.rmin, args.rmax))
    # Jacobian = np.sqrt(np.linalg.det(CovMetric.transpose('tor1', 'tor2', 'metric1', 'metric2')))  # Compute the Jacobian from the covariant metric tensor

    # Adjust time range if necessary
    if args.tstart <= time[0]:
        args.tstart = time[1]  # discard the initial output with no flux
    if args.tend == -1.0:
        args.tend = time[-2]  # discard the last output with flux from advection beyond the saved simulation

    density_rthetat = field_diag["density"].sel(tor1=slice(args.rmin, args.rmax))
    flux_rho_rthetat = field_diag["flux_rho"].sel(tor1=slice(args.rmin, args.rmax))
    flux_theta_rthetat = field_diag["flux_theta"].sel(tor1=slice(args.rmin, args.rmax))

    # Compute terms in conservation equation
    dndt_rthetat = density_rthetat.chunk({"time_diags": -1}).differentiate("time_diags")
    dndt_rthetat = dndt_rthetat.roll(time_diags=-1)  # correct for the diagnostic's flux being computed after Vlasov

    # non-periodic padded coordinate for derivative computation
    tor2pad = np.concatenate(
        [
            field_diag["tor2"].data[-tor2_pad_width:] - 2 * np.pi,
            field_diag["tor2"].data,
            field_diag["tor2"].data[:tor2_pad_width] + 2 * np.pi,
        ]
    )

    dflux_rhodr_rthetat = 1 / Jacobian * (Jacobian * flux_rho_rthetat).differentiate("tor1")

    dflux_thetadtheta_rthetat = Jacobian * flux_theta_rthetat
    dflux_thetadtheta_rthetat = (
        dflux_thetadtheta_rthetat.pad(tor2=(tor2_pad_width, tor2_pad_width), mode="wrap")
    ).assign_coords(tor2=tor2pad)
    dflux_thetadtheta_rthetat = (dflux_thetadtheta_rthetat.differentiate("tor2")).isel(
        tor2=slice(tor2_pad_width, -tor2_pad_width)
    )  # remove the ghost points after differentiation
    dflux_thetadtheta_rthetat = 1 / Jacobian * dflux_thetadtheta_rthetat

    divflux_rthetat = dflux_rhodr_rthetat + dflux_thetadtheta_rthetat

    # Time-averaged terms
    dndt_rtheta = dndt_rthetat.sel(time_diags=slice(args.tstart, args.tend)).mean(dim="time_diags")
    divflux_rtheta = divflux_rthetat.sel(time_diags=slice(args.tstart, args.tend)).mean(dim="time_diags")
    bilan_rtheta = dndt_rtheta + divflux_rtheta

    # Plotting of the time-averaged terms in the conservation equation
    for i in range(len(species)):
        dndt_rtheta_species = dndt_rtheta.sel(species=i)
        divflux_rtheta_species = divflux_rtheta.sel(species=i)
        bilan_rtheta_species = bilan_rtheta.sel(species=i)

        im = []

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        im.append(ax[0].pcolormesh(R_coord, Z_coord, dndt_rtheta_species, cmap="RdYlBu", norm=colors.CenteredNorm()))
        ax[0].set_xlabel("$R$")
        ax[0].set_ylabel("$Z$")
        ax[0].set_title(r"$\left<\frac{\partial n}{\partial t}\right>_t$")
        ax[0].set_aspect("equal", adjustable="box")
        fig.colorbar(im[0], ax=ax[0])

        im.append(
            ax[1].pcolormesh(R_coord, Z_coord, -divflux_rtheta_species, cmap="RdYlBu", norm=colors.CenteredNorm())
        )
        ax[1].set_xlabel("$R$")
        ax[1].set_title(r"$-\left<\nabla \cdot \Gamma\right>_t$")
        ax[1].set_aspect("equal", adjustable="box")
        fig.colorbar(im[1], ax=ax[1])

        im.append(ax[2].pcolormesh(R_coord, Z_coord, bilan_rtheta_species, cmap="RdYlBu", norm=colors.CenteredNorm()))
        ax[2].set_xlabel("$R$")
        ax[2].set_title(r"$\left<\frac{\partial n}{\partial t} + \nabla \cdot \Gamma\right>_t$")
        ax[2].set_aspect("equal", adjustable="box")
        fig.colorbar(im[2], ax=ax[2])

        fig.suptitle("Species " + str(i) + f"\n $t$ from {args.tstart:.2f} to {args.tend:.2f}")

        # Adjust layout
        plt.tight_layout()
        fig_name = "fig_conservation_2d_species" + str(i) + ".png"
        fig.savefig(fig_name)
        print("Figure saved: " + fig_name)

        # MG # TEST! Plotting the flux vector field at tend
        fig, ax = plt.subplots(1, 1)
        tor1_step = 5
        tor2_step = 5
        flux_rho_sel = flux_rho_rthetat.sel(
            time_diags=args.tend,
            species=i,
            tor1=slice(args.rmin, args.rmax, tor1_step),
            tor2=slice(0, 2 * np.pi, tor2_step),
        )
        flux_theta_sel = flux_theta_rthetat.sel(
            time_diags=args.tend,
            species=i,
            tor1=slice(args.rmin, args.rmax, tor1_step),
            tor2=slice(0, 2 * np.pi, tor2_step),
        )

        flux_R = flux_rho_sel * np.cos(field_diag["tor2"]) - flux_theta_sel * field_diag["tor1"] * np.sin(
            field_diag["tor2"]
        )
        flux_Z = flux_rho_sel * np.sin(field_diag["tor2"]) + flux_theta_sel * field_diag["tor1"] * np.cos(
            field_diag["tor2"]
        )

        ax.pcolormesh(
            R_coord,
            Z_coord,
            -divflux_rthetat.sel(time_diags=args.tend, species=i),
            cmap="RdYlBu",
            norm=colors.CenteredNorm(),
        )
        ax.quiver(
            R_coord.sel(tor1=slice(args.rmin, args.rmax, tor1_step), tor2=slice(0, 2 * np.pi, tor2_step)),
            Z_coord.sel(tor1=slice(args.rmin, args.rmax, tor1_step), tor2=slice(0, 2 * np.pi, tor2_step)),
            flux_R,
            flux_Z,
            width=0.002,
        )
        ax.set_xlabel("$R$")
        ax.set_ylabel("$Z$")
        ax.set_title("Species%d flux vector field at time %.2f" % (i, args.tend))
        ax.set_aspect("equal", adjustable="box")

        fig_name = "fig_flux_vector_species" + str(i) + ".png"
        fig.savefig(fig_name)
        print("Figure saved: " + fig_name)


if __name__ == "__main__":

    main()
