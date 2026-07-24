"""
Tool to quickly plot 2D variables directly from a HDF5 or NetCDF file

Usage :
        python plot_2d_var.py <filename> <variable_name>
"""

import argparse
import os

import h5py
import matplotlib.pyplot as plt


def plot_2d_var(filename, variable_name):
    """
    Plot a 2D variables in the (R, Z) plan
    """
    # Get the directory of the HDF5 file
    hdf5_dir = os.path.dirname(os.path.abspath(filename))

    # Open the HDF5 file
    with h5py.File(filename, "r") as f:
        # Check for R and Z or R_coord and Z_coord
        if "R" in f and "Z" in f:
            R = f["R"][:]
            Z = f["Z"][:]
        elif "R_coord" in f and "Z_coord" in f:
            R = f["R_coord"][:]
            Z = f["Z_coord"][:]
        else:
            raise ValueError("Neither (R, Z) nor (R_coord, Z_coord) found in the HDF5 file.")

        # Check if the variable exists in the file
        if variable_name not in f:
            raise ValueError(f"Variable '{variable_name}' not found in the HDF5 file.")

        # Read the variable
        var = f[variable_name][:]

        # Create the pcolor plot
        fig, ax = plt.subplots(1, 1)
        pc = ax.pcolormesh(R, Z, var, cmap="viridis")
        fig.colorbar(pc, label=variable_name)
        ax.set_xlabel("$R/a$")
        ax.set_ylabel("$Z/a$")
        ax.set_title(f"{variable_name}")

        # Save the figure in the HDF5 file's directory
        output_filename = os.path.join(hdf5_dir, f"fig_RZ_{variable_name}.png")
        plt.savefig(output_filename, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Plot saved as: {output_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot a 2D variable from an HDF5 file.")
    parser.add_argument("filename", type=str, help="Path to the HDF5 file")
    parser.add_argument("variable_name", type=str, help="Name of the variable to plot")
    args = parser.parse_args()

    plot_2d_var(args.filename, args.variable_name)
