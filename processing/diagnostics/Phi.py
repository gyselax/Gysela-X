from Field import Field
import argparse
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    # Read the arguments of the python program
    parser = argparse.ArgumentParser(description="Phi Diagnostic")
    parser.add_argument(
        "--path",
        required=True,
        type=str,
        help="Path to the hdf5 file containing the export quantities including electrostatic_potential_tor2D",
    )
    args = parser.parse_args()

    # Read the data file
    field_diag = Field(args.path)
    phi = field_diag.load(quantity="electrostatic_potential_tor2D")
    R_coord = field_diag.load(quantity="R_coord")
    Z_coord = field_diag.load(quantity="Z_coord")
    tor1 = field_diag.load(quantity="tor1")
    time = field_diag.load(quantity="time_saved")

    # Select the data for plotting
    phi_final = phi.isel(time=-1)
    phi_rt = phi.mean(dim="tor2")
    final_time = time[-1].values

    # Plotting of the electric potential at the end of the simulation
    fig, ax = plt.subplots(1, 1)
    c = ax.pcolormesh(R_coord, Z_coord, phi_final, cmap="viridis")
    ax.set_xlabel("$R/a$")
    ax.set_ylabel("$Z/a$")
    ax.set_title(r"$\phi$ at time t={}".format(final_time))
    fig.colorbar(c, ax=ax)

    # Adjust layout
    plt.tight_layout()
    fig_name = "fig_electric_potential_final.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)

    # Plotting of the time evolution of the electric potential averaged poloidally
    fig, ax = plt.subplots(1, 1)
    c = ax.pcolormesh(tor1, time, np.log(np.abs(phi_rt)), cmap="viridis")
    ax.set_xlabel("$r/a$")
    ax.set_ylabel("time")
    ax.set_title(r"$\ln(|\phi|)$")
    fig.colorbar(c, ax=ax)

    # Adjust layout
    plt.tight_layout()
    fig_name = "fig_electric_potential_time_evolution.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)
