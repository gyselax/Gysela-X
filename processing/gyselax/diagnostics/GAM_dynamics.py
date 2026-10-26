"""Diagnostic script for plotting the electrostatic potential."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from gyselax.diagnostics.Field import Field


def int_or_float(value: str) -> int | float:
    """Parse a string as int or float, preserving the distinction.

    '1'  → int   → interpreted as a timestep index
    '1.' → float → interpreted as a physical time value
    """
    try:
        float_value = float(value)
        int_value = int(float_value)
        return int_value if int_value == float_value and "." not in value else float_value
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid int or float") from exc


def setup_GAM_dynamics_parser(parser):
    """Setup the parser for the phi command."""
    parser.add_argument(
        "-i",
        "--path",
        required=True,
        type=str,
        help="Path to the directory containing the simulation's results.",
    )
    parser.add_argument(
        "-t",
        "--time",
        required=False,
        type=int_or_float,
        default=None,
        help="Time value (e.g. '1' → int -> timestep, '1.' or '1.0' → float -> time).",
    )
    parser.add_argument(
        "-o",
        "--output",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=False,
        help="output directory for the plots (default: simulation folder)",
    )


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="GAM Dynamics", formatter_class=argparse.RawTextHelpFormatter)
        setup_GAM_dynamics_parser(parser)
        args = parser.parse_args()

    # Set the output dir
    output_dir = args.output if args.output else args.path
    os.makedirs(output_dir, exist_ok=True)

    # Read the data file
    field_diag = Field(args.path)
    R_coord = field_diag["R_coord"]
    Z_coord = field_diag.Z_coord
    tor1 = field_diag.tor1

    # Remove initial time
    electrostatic_potential = field_diag.electrostatic_potential
    if "tor3" in electrostatic_potential.dims:
        electrostatic_potential = field_diag.electrostatic_potential.isel(tor3=0)
    time_name = electrostatic_potential.dims[0]
    electrostatic_potential = electrostatic_potential.isel({time_name: slice(1, None)})
    time = field_diag[time_name]
    time = time.isel({time_name: slice(1, None)})

    # Truncate to args.time
    if args.time is not None:
        if isinstance(args.time, int):
            stop = args.time + 1
        else:
            stop = int(np.argmin(np.abs(time.values - args.time))) + 1
        electrostatic_potential = electrostatic_potential.isel({time_name: slice(None, stop)})
        time = time.isel({time_name: slice(None, stop)})

    # Select the data for plotting
    electrostatic_potential_final = electrostatic_potential.isel({time_name: -1})
    electrostatic_potential_rt = electrostatic_potential.mean(dim="tor2")  # poloidal average of the potential
    electrostatic_potential_rmean_t = electrostatic_potential_rt.isel(
        tor1=int(np.size(tor1) / 2)
    )  # Select data at mid-radius
    electrostatic_potential_rmean_t = electrostatic_potential_rmean_t / electrostatic_potential_rmean_t.isel(
        {time_name: 0}
    )  # Normalise to the initial time
    final_time = time[-1].values

    # Plotting of the electric potential at the end of the simulation
    fig, ax = plt.subplots(1, 1)
    c = ax.pcolormesh(R_coord, Z_coord, electrostatic_potential_final, cmap="viridis")
    ax.set_xlabel("$R/a$")
    ax.set_ylabel("$Z/a$")
    ax.set_title(rf"$\phi$ at time t={final_time}")
    fig.colorbar(c, ax=ax)

    # Adjust layout
    plt.tight_layout()
    fig_name = f"fig_electric_potential_final_{final_time}.png"
    fig_path = os.path.join(output_dir, fig_name)
    fig.savefig(fig_path)
    print("Figure saved: " + fig_path)

    # Plotting of the time evolution of the electric potential averaged poloidally
    fig, ax = plt.subplots(1, 1)
    c = ax.pcolormesh(tor1, time, np.log(np.abs(electrostatic_potential_rt)), cmap="viridis")
    ax.set_xlabel("$r/a$")
    ax.set_ylabel("time")
    ax.set_title(r"$\ln(|\phi|)$")
    fig.colorbar(c, ax=ax)

    # Adjust layout
    plt.tight_layout()
    fig_name = f"fig_electric_potential_time_evolution_{final_time}.png"
    fig_path = os.path.join(output_dir, fig_name)
    fig.savefig(fig_path)
    print("Figure saved: " + fig_path)

    # Plotting of the time evolution of the electric potential averaged poloidally normalised
    fig, ax = plt.subplots(1, 1)
    electrostatic_potential_rmean_t.plot.line(x=f"{time_name}", color="b", linestyle="-", marker="+")
    ax.set_xlabel("time")
    ax.set_ylabel("$\\phi_{00}(r=a/2)/ \\phi_{00}(r=a/2,t=0)$")

    # Adjust layout
    plt.tight_layout()
    fig_name = f"fig_electric_potential_normalised_time_evolution_{final_time}.png"
    fig_path = os.path.join(output_dir, fig_name)
    fig.savefig(fig_path)
    print("Figure saved: " + fig_path)
