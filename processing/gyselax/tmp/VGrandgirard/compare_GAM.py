"""Module to compare GAM (Geodesic Acoustic Mode) results from multiple directories."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from gyselax.diagnostics.Field import Field

plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 14


def process_directory(directory, max_time_requested=None, print_max_time=True):
    """
    Load and process data from a given directory, limiting to the requested time.

    Args:
        directory (str): Path to the directory containing simulation results.
        max_time_requested (float, optional): Maximum time to include in the plot. Defaults to None.
        print_max_time (bool, optional): Whether to print the maximum simulation time. Defaults to True.

    Returns:
        tuple: (time, electrostatic_potential_rmean_t, time_name, max_simulation_time)
               Returns (None, None, None, None) if an error occurs.
    """
    try:
        field = Field(directory)
        tor1 = field.tor1

        electrostatic_potential = field.electrostatic_potential
        time_name = electrostatic_potential.dims[0]

        # Remove initial time
        electrostatic_potential = electrostatic_potential.isel({time_name: slice(1, None)})
        time = field[time_name]
        time = time.isel({time_name: slice(1, None)})

        # Extract the maximum simulation time
        max_simulation_time = time[-1].values
        if print_max_time:
            print(f"Maximum simulation time for {directory}: {max_simulation_time}")

        # Determine the final time to use
        if max_time_requested is not None:
            final_time = min(max_time_requested, max_simulation_time)
            if max_time_requested > max_simulation_time:
                print(
                    f"Warning: Requested time ({max_time_requested}) exceeds maximum simulation time ({max_simulation_time}) for directory {directory}. Plotting up to {max_simulation_time}."
                )
        else:
            final_time = max_simulation_time

        # Filter data up to the final time
        time_values = time.values
        mask = time_values <= final_time
        time_filtered = time.isel({time_name: mask})
        electrostatic_potential_filtered = electrostatic_potential.isel({time_name: mask})

        # Poloidal average and selection at mid-radius
        electrostatic_potential_rt = electrostatic_potential_filtered.mean(dim="tor2")
        electrostatic_potential_rmean_t = electrostatic_potential_rt.isel(tor1=int(np.size(tor1) / 2))

        # Normalise by the initial time value
        electrostatic_potential_rmean_t = electrostatic_potential_rmean_t / electrostatic_potential_rmean_t.isel(
            {time_name: 0}
        )

        return time_filtered, electrostatic_potential_rmean_t, time_name, max_simulation_time

    except FileNotFoundError as e:
        print(f"Error processing directory {directory}: {e}")
        return None, None, None, None


def main():
    """
    Main function to compare GAM (Geodesic Acoustic Mode) results from multiple directories.
    """
    parser = argparse.ArgumentParser(description="Compare GAM results from multiple GyselaX simulation directories.")
    parser.add_argument("directories", nargs="+", help="List of directories containing simulation results to compare.")
    parser.add_argument(
        "-t",
        "--time",
        type=float,
        default=None,
        help="Desired final time for the plot. If not specified, uses the minimum maximum simulation time across all directories.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output filename for the figure. If not specified, it is generated automatically.",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="List of custom labels for each directory. Must match the number of directories.",
    )
    parser.add_argument(
        "--markevery",
        type=int,
        default=1,
        help="Display a marker every N points for directories starting from the second one (default: 1).",
    )
    parser.add_argument(
        "--title", type=str, default="", help="Title for the figure. Defaults to empty string (no title)."
    )
    args = parser.parse_args()

    # Validate that the time is positive if specified
    if args.time is not None and args.time <= 0:
        raise ValueError("Final time must be a positive real number.")

    # Validate labels if provided
    if args.labels is not None and len(args.labels) != len(args.directories):
        raise ValueError(
            f"Number of labels ({len(args.labels)}) not equal to number of directories ({len(args.directories)})."
        )

    plt.figure(figsize=(12.5, 7.5))
    time_data = None
    max_simulation_times = []
    final_time_for_plot = args.time

    # First pass: collect all maximum simulation times
    for directory in args.directories:
        _, _, _, max_simulation_time = process_directory(directory, print_max_time=True)
        if max_simulation_time is not None:
            max_simulation_times.append(max_simulation_time)

    if not max_simulation_times:
        print("No valid directories found. No figure generated.")
        return

    # If no time is specified, use the minimum maximum simulation time across all simulations
    if final_time_for_plot is None:
        final_time_for_plot = min(max_simulation_times)
        print(f"Using the minimum maximum simulation time across all simulations: {final_time_for_plot}")

    # Second pass: plot the data
    markers = ["+", "o", "x", "s", "^", "D", "*"]
    for i, directory in enumerate(args.directories):
        time, electrostatic_potential_rmean_t, time_name, _ = process_directory(
            directory, final_time_for_plot, print_max_time=False
        )
        if time is None:
            continue

        # Use custom label if provided, otherwise use directory name
        if args.labels is not None:
            label = args.labels[i]
        else:
            label = os.path.basename(os.path.normpath(directory))

        # Plot the curve
        if i == 0:
            # First directory: only line, no markers
            electrostatic_potential_rmean_t.plot.line(x=time_name, label=label)
        else:
            # Other directories: line with markers
            marker = markers[(i - 1) % len(markers)]
            electrostatic_potential_rmean_t.plot.line(
                x=time_name, label=label, marker=marker, markerfacecolor="none", markevery=args.markevery, markersize=8
            )

        # Keep time data for the x-axis
        if time_data is None:
            time_data = time

    if time_data is None:
        print("No valid data found. No figure generated.")
        return

    plt.xlabel("time")
    plt.ylabel(r"$\phi_{00}(r=a/2) / \phi_{00}(r=a/2,t=0)$")
    plt.legend()
    if args.title:
        plt.title(args.title)
    plt.tight_layout()

    # Generate output filename if not specified
    if args.output is None:
        if args.time is not None:
            output_name = f"fig_comp_GAM_evolution_t{args.time}.png"
        else:
            output_name = f"fig_comp_GAM_evolution_{final_time_for_plot}.png"
    else:
        output_name = args.output

    plt.savefig(output_name)
    print(f"Figure saved: {output_name}")


if __name__ == "__main__":
    main()
