# SPDX-License-Identifier: MIT

"""
This script compares gvec equilibria with the culham equilibria for a given input example.
It plots the different quantities (geometry, electric potential, densities, magnetic field)
using the different methods side by side.

@author: P. Krah
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr

from gyselax.initialisation import init_magnetconfig


def load_equilibrium(geometry_choice, output_prefix):
    """
    Load existing equilibrium from file.

    Parameters:
    -----------
    geometry_choice : str
        'culham' or 'gvec'
    output_prefix : str
        Prefix for output files

    Returns:
    --------
    tuple
        (ds_magnetconf, ds_potential, output_file) or (None, None, None) if file doesn't exist
    """
    output_file = f"{output_prefix}_{geometry_choice}.nc"

    if not Path(output_file).exists():
        print(f"\n=== Equilibrium file not found: {output_file} ===")
        return None, None, None

    print(f"\n=== Loading existing {geometry_choice.upper()} equilibrium ===")
    print(f"Loading from: {output_file}")

    # Load the full dataset
    ds_gysela = xr.open_dataset(output_file)

    # Extract the relevant components
    # Magnetic configuration components
    ds_magnetconf = xr.Dataset(
        {
            "R_coord": ds_gysela.R_coord,
            "Z_coord": ds_gysela.Z_coord,
            "tor1": ds_gysela.tor1,
            "tor2": ds_gysela.tor2,
            "dPsidr_tor1": ds_gysela.dPsidr_tor1,
            "current_tor1": ds_gysela.current_tor1,
            "safety_factor_tor1": ds_gysela.safety_factor_tor1,
            "B_norm": ds_gysela.B_norm,
            "B_tor1_contra": ds_gysela.B_tor1_contra,
            "B_tor2_contra": ds_gysela.B_tor2_contra,
            "B_tor3_contra": ds_gysela.B_tor3_contra,
            "density_sptor2D": ds_gysela.density_sptor2D,
            "temperature_sptor2D": ds_gysela.temperature_sptor2D,
            "parallel_momentum_sptor2D": ds_gysela.parallel_momentum_sptor2D,
            "species": ds_gysela.species,
        }
    )

    # Add tor3 if available
    if "tor3" in ds_gysela:
        ds_magnetconf["tor3"] = ds_gysela.tor3

    print(f"Successfully loaded {geometry_choice.upper()} equilibrium")
    return ds_magnetconf


def generate_equilibrium(input_file, geometry_choice):
    """
    Generate equilibrium using specified geometry method.

    Parameters:
    -----------
    input_file : str
        Path to input YAML file
    geometry_choice : str
        'culham' or 'gvec'

    Returns:
    --------
    tuple
        ds_magnetconfig
    """
    print(f"\n=== Generating {geometry_choice.upper()} equilibrium ===")

    # Generate magnetic configuration
    [
        ds_mesh,
        ds_species_info,
        _,
        ds_radialprofiles,
        ds_geometry,
        ds_magnetfield,
    ] = init_magnetconfig.init_all(input_file, geometry_choice)
    ds_magnetconfig = xr.merge([ds_mesh, ds_species_info, ds_radialprofiles, ds_geometry, ds_magnetfield])

    return ds_magnetconfig


def compare_geometry(datasets, output_dir="comparison_plots", methods=None):
    """
    Compare geometry between multiple methods by plotting coordinate lines on top of each other.

    Parameters:
    -----------
    datasets : list
        List of xarray Datasets to compare
    output_dir : str
        Output directory for plots
    methods : list, optional
        List of method names corresponding to datasets
    """
    print("\n=== Comparing Geometry ===")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Validate inputs
    if not isinstance(datasets, list):
        datasets = [datasets]
    if methods is None:
        methods = [f"Method {i+1}" for i in range(len(datasets))]
    if len(datasets) != len(methods):
        raise ValueError(f"Number of datasets ({len(datasets)}) must match number of methods ({len(methods)})")

    # Plot geometry comparison
    _, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Colors and markers for different methods
    colors = ["red", "black", "blue", "green", "orange", "purple", "brown", "pink"]
    markers = ["x", "o", "s", "^", "v", "D", "*", "+"]
    iphi = 0

    # Process each dataset
    for idx, (ds, method) in enumerate(zip(datasets, methods)):
        # Get dimensions
        nb_dims = len(ds.R_coord.dims)

        # Debug information
        print(f"{method} R_coord shape: {ds.R_coord.shape}")
        print(f"{method} Z_coord shape: {ds.Z_coord.shape}")

        # Extract geometry
        R = ds.R_coord if nb_dims == 2 else ds.R_coord.isel(tor3=iphi)
        Z = ds.Z_coord if nb_dims == 2 else ds.Z_coord.isel(tor3=iphi)

        print(f"{method} R range: [{R.min().values:.3f}, {R.max().values:.3f}]")
        print(f"{method} Z range: [{Z.min().values:.3f}, {Z.max().values:.3f}]")
        print(f"{method} R shape: {R.shape}, Z shape: {Z.shape}")

        # Sample points for visualisation (every nth point to avoid overcrowding)
        # Show ~20 points per dimension
        sample_rate = max(1, R.shape[0] // 20)

        # Plot with different markers and colors
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        ax.scatter(
            R.values[::sample_rate, ::sample_rate],
            Z.values[::sample_rate, ::sample_rate],
            c=color,
            s=20,
            marker=marker,
            alpha=0.8,
            label=f"{method} grid points",
        )

    # Create title from all method names
    method_str = " vs ".join(methods)
    ax.set_xlabel("$R/a$")
    ax.set_ylabel("$Z/a$")
    ax.set_title(f"Geometry Comparison: {method_str}")
    ax.axis("scaled")
    ax.grid(True, alpha=0.3)

    # Add legend
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"{output_dir}/geometry_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Geometry comparison saved to: {output_dir}/geometry_comparison.png")


def compare_magnetic_field(datasets, output_dir="comparison_plots", methods=None):
    """
    Compare magnetic field between multiple methods with comprehensive analysis.

    Parameters:
    -----------
    datasets : list
        List of xarray Datasets to compare
    output_dir : str
        Output directory for plots
    methods : list, optional
        List of method names corresponding to datasets
    """
    print("\n=== Comparing Magnetic Field ===")

    os.makedirs(output_dir, exist_ok=True)

    # Validate inputs
    if not isinstance(datasets, list):
        datasets = [datasets]
    if methods is None:
        methods = [f"Method {i+1}" for i in range(len(datasets))]
    if len(datasets) != len(methods):
        raise ValueError(f"Number of datasets ({len(datasets)}) must match number of methods ({len(methods)})")

    # Colors and linestyles for different methods
    method_colors = ["blue", "red", "green", "orange", "purple", "brown", "pink", "gray"]
    method_linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    method_markers = ["o", "s", "^", "v", "D", "*", "+", "x"]

    # Create subplots for comprehensive B field analysis
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    method_str = " vs ".join(methods)
    fig.suptitle(f"Magnetic Field Comparison: {method_str}", fontsize=16)

    # B_norm comparison at mid-plane (pcolor plots)
    iphi = 0

    # Plot first two methods in pcolormesh plots (or just first if only one)
    for plot_idx, ds_idx in enumerate([0, 1][: min(2, len(datasets))]):
        ds = datasets[ds_idx]
        method = methods[ds_idx]
        nb_dims = len(ds.R_coord.dims)

        R_coord = ds.R_coord if nb_dims == 2 else ds.R_coord.isel(tor3=iphi)
        Z_coord = ds.Z_coord if nb_dims == 2 else ds.Z_coord.isel(tor3=iphi)
        B_norm = ds.B_norm if nb_dims == 2 else ds.B_norm.isel(tor3=iphi)

        im = axes[0, plot_idx].pcolormesh(R_coord, Z_coord, B_norm, cmap="viridis")
        axes[0, plot_idx].set_xlabel("$R/a$")
        axes[0, plot_idx].set_ylabel("$Z/a$")
        axes[0, plot_idx].set_title(f"{method} $\\|B\\|$")
        plt.colorbar(im, ax=axes[0, plot_idx])
        axes[0, plot_idx].axis("scaled")

    # B_norm as function of r for 3 different angles in one common plot
    # Use first dataset to determine angles
    angles = [0, len(datasets[0].tor2) // 4, len(datasets[0].tor2) // 2]  # 0°, 90°, 180°
    angle_labels = ["θ=0°", "θ=90°", "θ=180°"]

    for angle_idx, angle_label in zip(angles, angle_labels):
        for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
            color = method_colors[ds_idx % len(method_colors)]
            ls = method_linestyles[ds_idx % len(method_linestyles)]
            marker = method_markers[ds_idx % len(method_markers)]

            axes[0, 2].plot(
                ds.tor1,
                ds.B_norm.isel(tor2=angle_idx),
                color=color,
                linestyle=ls,
                marker=marker if ds_idx > 0 else None,
                markersize=2 if ds_idx > 0 else 0,
                label=f"{method} {angle_label}",
                linewidth=2,
                alpha=0.8 if ds_idx == 0 else 0.6,
            )

    axes[0, 2].set_xlabel("$r/a$")
    axes[0, 2].set_ylabel("$\\|B\\|$")
    axes[0, 2].set_title("B_norm vs r at different angles")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # B vector components as function of r at different angles
    # B^r vs r at different angles
    for angle_idx, angle_label in zip(angles, angle_labels):
        for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
            color = method_colors[ds_idx % len(method_colors)]
            ls = method_linestyles[ds_idx % len(method_linestyles)]
            marker = method_markers[ds_idx % len(method_markers)]

            axes[1, 0].plot(
                ds.tor1,
                ds.B_tor1_contra.isel(tor2=angle_idx),
                color=color,
                linestyle=ls,
                marker=marker if ds_idx > 0 else None,
                markersize=2 if ds_idx > 0 else 0,
                label=f"{method} B^r {angle_label}",
                linewidth=2,
                alpha=0.8 if ds_idx == 0 else 0.6,
            )

    axes[1, 0].set_xlabel("$r/a$")
    axes[1, 0].set_ylabel("$B^r$")
    axes[1, 0].set_title("B^r vs r at different angles")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # B^θ vs r at different angles
    for angle_idx, angle_label in zip(angles, angle_labels):
        for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
            color = method_colors[ds_idx % len(method_colors)]
            ls = method_linestyles[ds_idx % len(method_linestyles)]
            marker = method_markers[ds_idx % len(method_markers)]

            axes[1, 1].plot(
                ds.tor1,
                ds.B_tor2_contra.isel(tor2=angle_idx),
                color=color,
                linestyle=ls,
                marker=marker if ds_idx > 0 else None,
                markersize=2 if ds_idx > 0 else 0,
                label=f"{method} B^θ {angle_label}",
                linewidth=2,
                alpha=0.8 if ds_idx == 0 else 0.6,
            )

    axes[1, 1].set_xlabel("$r/a$")
    axes[1, 1].set_ylabel("$B^θ$")
    axes[1, 1].set_title("B^θ vs r at different angles")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # B^φ vs r at different angles
    for angle_idx, angle_label in zip(angles, angle_labels):
        for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
            color = method_colors[ds_idx % len(method_colors)]
            ls = method_linestyles[ds_idx % len(method_linestyles)]
            marker = method_markers[ds_idx % len(method_markers)]

            axes[1, 2].plot(
                ds.tor1,
                ds.B_tor3_contra.isel(tor2=angle_idx),
                color=color,
                linestyle=ls,
                marker=marker if ds_idx > 0 else None,
                markersize=2 if ds_idx > 0 else 0,
                label=f"{method} B^φ {angle_label}",
                linewidth=2,
                alpha=0.8 if ds_idx == 0 else 0.6,
            )

    axes[1, 2].set_xlabel("$r/a$")
    axes[1, 2].set_ylabel("$B^φ$")
    axes[1, 2].set_title("B^φ vs r at different angles")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    # B_norm and components as function of θ at r=a (maximal radius)
    r_max_idx = -1  # r=a
    for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
        color = method_colors[ds_idx % len(method_colors)]
        ls = method_linestyles[ds_idx % len(method_linestyles)]
        marker = method_markers[ds_idx % len(method_markers)]

        axes[2, 0].plot(
            ds.tor2,
            ds.B_norm.isel(tor1=r_max_idx),
            color=color,
            linestyle=ls,
            marker=marker if ds_idx > 0 else None,
            markersize=2 if ds_idx > 0 else 0,
            label=method,
            linewidth=2,
            alpha=0.8 if ds_idx == 0 else 0.6,
        )
    axes[2, 0].set_xlabel(r"$\theta$")
    axes[2, 0].set_ylabel("$\\|B\\|$")
    axes[2, 0].set_title("B_norm vs θ at r=a")
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    # B_norm and components as function of θ at r=0.5a
    r_half_idx = len(datasets[0].tor1) // 2  # r≈0.5a
    for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
        color = method_colors[ds_idx % len(method_colors)]
        ls = method_linestyles[ds_idx % len(method_linestyles)]
        marker = method_markers[ds_idx % len(method_markers)]

        axes[2, 1].plot(
            ds.tor2,
            ds.B_norm.isel(tor1=r_half_idx),
            color=color,
            linestyle=ls,
            marker=marker if ds_idx > 0 else None,
            markersize=2 if ds_idx > 0 else 0,
            label=method,
            linewidth=2,
            alpha=0.8 if ds_idx == 0 else 0.6,
        )
    axes[2, 1].set_xlabel(r"$\theta$")
    axes[2, 1].set_ylabel("$\\|B\\|$")
    axes[2, 1].set_title("B_norm vs θ at r=0.5a")
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)

    # B vector components as function of θ at r=a
    for ds_idx, (ds, method) in enumerate(zip(datasets, methods)):
        color = method_colors[ds_idx % len(method_colors)]
        ls = method_linestyles[ds_idx % len(method_linestyles)]
        marker = method_markers[ds_idx % len(method_markers)]

        axes[2, 2].plot(
            ds.tor2,
            ds.B_tor1_contra.isel(tor1=r_max_idx),
            color=color,
            linestyle=ls,
            marker=marker if ds_idx > 0 else None,
            markersize=2 if ds_idx > 0 else 0,
            label=f"{method} B^r",
            linewidth=2,
            alpha=0.8 if ds_idx == 0 else 0.6,
        )
        axes[2, 2].plot(
            ds.tor2,
            ds.B_tor2_contra.isel(tor1=r_max_idx),
            color=color,
            linestyle=ls,
            marker=marker if ds_idx > 0 else None,
            markersize=2 if ds_idx > 0 else 0,
            label=f"{method} B^θ",
            linewidth=2,
            alpha=0.8 if ds_idx == 0 else 0.6,
        )
    axes[2, 2].set_xlabel(r"$\theta$")
    axes[2, 2].set_ylabel("$B^i$")
    axes[2, 2].set_title("B components vs θ at r=a")
    axes[2, 2].legend()
    axes[2, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/magnetic_field_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Magnetic field comparison saved to: {output_dir}/magnetic_field_comparison.png")


def compare_metric_tensor(datasets, output_dir="comparison_plots", methods=None):
    """
    Compare metric tensor components between multiple methods as a function of r.
    Plots the 6 independent components of the covariant metric tensor.

    Parameters:
    -----------
    datasets : list
        List of xarray Datasets to compare
    output_dir : str
        Output directory for plots
    methods : list, optional
        List of method names corresponding to datasets
    """
    print("\n=== Comparing Metric Tensor ===")

    os.makedirs(output_dir, exist_ok=True)

    # Validate inputs
    if not isinstance(datasets, list):
        datasets = [datasets]
    if methods is None:
        methods = [f"Method {i+1}" for i in range(len(datasets))]
    if len(datasets) != len(methods):
        raise ValueError(f"Number of datasets ({len(datasets)}) must match number of methods ({len(methods)})")

    # Colors and linestyles for different methods
    method_colors = ["blue", "red", "green", "orange", "purple", "brown", "pink", "gray"]
    method_linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    method_markers = ["o", "s", "^", "v", "D", "*", "+", "x"]
    iphi = 0

    # Extract metric tensors for all datasets
    metrics = []
    for ds in datasets:
        has_tor3 = "tor3" in ds.CovariantMetricTensor.dims
        if has_tor3:
            metrics.append(ds.CovariantMetricTensor.isel(tor3=iphi, tor2=0))
        else:
            metrics.append(ds.CovariantMetricTensor.isel(tor2=0))

    # Extract the 6 independent components
    # g_11, g_12, g_13, g_22, g_23, g_33
    components = [
        (0, 0, "g_{rr}"),
        (0, 1, "g_{rt}"),
        (0, 2, "g_{rz}"),
        (1, 1, "g_{tt}"),
        (1, 2, "g_{tz}"),
        (2, 2, "g_{zz}"),
    ]

    # Create subplots: 2 rows x 3 columns for 6 components
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    method_str = " vs ".join(methods)
    fig.suptitle(f"Metric Tensor Comparison: {method_str}", fontsize=16)
    axes = axes.flatten()

    # Plot each component
    for comp_idx, (i, j, label) in enumerate(components):
        ax = axes[comp_idx]

        # Plot all methods
        for ds_idx, (ds, method, metric) in enumerate(zip(datasets, methods, metrics)):
            color = method_colors[ds_idx % len(method_colors)]
            ls = method_linestyles[ds_idx % len(method_linestyles)]
            marker = method_markers[ds_idx % len(method_markers)]

            # Extract component values
            g = metric.isel(metric1=i, metric2=j).values
            tor1 = ds.tor1.values

            # Plot with different styles for each method
            ax.plot(
                tor1,
                g,
                color=color,
                linestyle=ls,
                marker=marker if ds_idx > 0 else None,
                markersize=2 if ds_idx > 0 else 0,
                label=method,
                linewidth=2,
                alpha=0.8 if ds_idx == 0 else 0.6,
            )

        ax.set_xlabel("$r/a$")
        ax.set_ylabel(f"${label}$")
        ax.set_title(f"${label}$ vs $r/a$")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/metric_tensor_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Metric tensor comparison saved to: {output_dir}/metric_tensor_comparison.png")


def main():
    """
    Compare the equilibria generated by the culham and gvec methods.

    Parameters:
    -----------
    load_existing : bool
        If True, try to load existing equilibria. If False or loading fails, generate new ones.
    """
    # Hardcoded values
    input_file = Path("input_examples/init_TokamAxi_culham.yaml")
    input_file = Path("input_examples/init_TokamAxi_RH_small.yaml")
    output_dir = "comparison_plots/CULHAM_vs_GVEC"
    prefix = "equilibrium"

    print(f"Comparing equilibria for input file: {input_file}")
    methods = ["culham", "gvec"]

    # Generate equilibria for all methods
    datasets = [generate_equilibrium(input_file, method, prefix) for method in methods]

    # Create comparison plots
    compare_geometry(datasets, output_dir, methods=methods)
    compare_magnetic_field(datasets, output_dir, methods=methods)
    compare_metric_tensor(datasets, output_dir, methods=methods)

    print("\n=== Comparison Complete ===")
    print("All comparison plots saved to: {output_dir}/")


if __name__ == "__main__":
    main()
