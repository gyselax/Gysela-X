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
        help="Path to the directory containing the simulation's results.",
    )
    args = parser.parse_args()

    # Read the data file
    field_diag = Field(args.path)
    R_coord = field_diag["R_coord"]
    Z_coord = field_diag.Z_coord
    tor1 = field_diag.tor1

    # Remove initial time
    phi = field_diag.electrostatic_potential_tor2D
    time_name = phi.dims[0]
    phi = phi.isel({time_name: slice(1, None)})
    time = field_diag[time_name]
    time = time.isel({time_name: slice(1, None)})

    # Select the data for plotting
    phi_final = phi.isel({time_name: -1})
    phi_rt = phi.mean(dim="tor2")  # poloidal average of the potential
    phi_rmean_t = phi_rt.isel(tor1=int(np.size(tor1) / 2))  # Select data at mid-radius
    phi_rmean_t = phi_rmean_t / phi_rmean_t.isel({time_name: 0})  # Normalise to the initial time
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

    # Plotting of the time evolution of the electric potential averaged poloidally normalised
    fig, ax = plt.subplots(1, 1)
    phi_rmean_t.plot.line(x=f"{time_name}", color="b", linestyle="-", marker="+")
    ax.set_xlabel("time")
    ax.set_ylabel("$\phi_{00}(r=a/2)/ \phi_{00}(r=a/2,t=0)$")

    # Adjust layout
    plt.tight_layout()
    fig_name = "fig_electric_potential_normalised_time_evolution.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)
