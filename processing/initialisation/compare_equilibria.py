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
import numpy as np
import xarray as xr

import initialisation.init_culham_magnetconfig as init_magnetconfig
import initialisation.init_distribution_function as init_fdistribu
import initialisation.init_electric_potential as init_potential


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
            "Upar_sptor2D": ds_gysela.Upar_sptor2D,
            "species": ds_gysela.species,
        }
    )

    # Add tor3 if available
    if "tor3" in ds_gysela:
        ds_magnetconf["tor3"] = ds_gysela.tor3

    # Electric potential component
    ds_potential = xr.Dataset(
        {
            "electrostatic_potential_tor2D": ds_gysela.electrostatic_potential_tor2D,
        }
    )

    print(f"Successfully loaded {geometry_choice.upper()} equilibrium")
    return ds_magnetconf, ds_potential, output_file


def generate_equilibrium(input_file, geometry_choice, output_prefix):
    """
    Generate equilibrium using specified geometry method.

    Parameters:
    -----------
    input_file : str
        Path to input YAML file
    geometry_choice : str
        'culham' or 'gvec'
    output_prefix : str
        Prefix for output files

    Returns:
    --------
    tuple
        (ds_magnetconf, ds_potential, output_file)
    """
    print(f"\n=== Generating {geometry_choice.upper()} equilibrium ===")

    # Set geometry choice in the module
    if geometry_choice == "gvec":
        init_magnetconfig.GVEC_AVAILABLE = True
        print("Using GVEC geometry")
    elif geometry_choice == "culham":
        init_magnetconfig.GVEC_AVAILABLE = False
        print("Using Culham geometry")
    else:
        raise ValueError("Invalid geometry choice. Please choose culham or gvec.")

    # Generate magnetic configuration
    ds_info = init_magnetconfig.init_culham_magnetconfig(input_file)
    ds_magnetconf = xr.merge(ds_info)

    # Compute the initial distribution function
    ds_fdistribu = init_fdistribu.init_Maxwellian(ds_magnetconf)

    # Compute the initial electric potential
    ds_potential = init_potential.GAM_initialisation(ds_magnetconf, input_file)

    # Save to file
    output_file = f"{output_prefix}_{geometry_choice}.nc"
    ds_gysela = xr.merge([ds_magnetconf, ds_fdistribu, ds_potential])
    ds_gysela.to_netcdf(path=output_file, mode="w", engine="netcdf4")
    print(f"Saved equilibrium to: {output_file}")

    return ds_magnetconf, ds_potential, output_file


def compare_geometry(ds_culham, ds_gvec, output_dir="comparison_plots"):
    """
    Compare geometry between culham and gvec methods by plotting coordinate lines on top of each other.
    """
    print("\n=== Comparing Geometry ===")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Plot geometry comparison
    _, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Get full coordinate grids for contour plotting
    nb_dims_culham = len(ds_culham.R_coord.dims)
    nb_dims_gvec = len(ds_gvec.R_coord.dims)
    iphi = 0

    # Debug information
    print(f"Culham R_coord shape: {ds_culham.R_coord.shape}")
    print(f"Culham Z_coord shape: {ds_culham.Z_coord.shape}")
    print(f"GVEC R_coord shape: {ds_gvec.R_coord.shape}")
    print(f"GVEC Z_coord shape: {ds_gvec.Z_coord.shape}")

    # Culham geometry
    R_culham = ds_culham.R_coord if nb_dims_culham == 2 else ds_culham.R_coord.isel(tor3=iphi)
    Z_culham = ds_culham.Z_coord if nb_dims_culham == 2 else ds_culham.Z_coord.isel(tor3=iphi)

    print(f"Culham R range: [{R_culham.min().values:.3f}, {R_culham.max().values:.3f}]")
    print(f"Culham Z range: [{Z_culham.min().values:.3f}, {Z_culham.max().values:.3f}]")

    # GVEC geometry
    R_gvec = ds_gvec.R_coord if nb_dims_gvec == 2 else ds_gvec.R_coord.isel(tor3=iphi)
    Z_gvec = ds_gvec.Z_coord if nb_dims_gvec == 2 else ds_gvec.Z_coord.isel(tor3=iphi)

    print(f"GVEC R range: [{R_gvec.min().values:.3f}, {R_gvec.max().values:.3f}]")
    print(f"GVEC Z range: [{Z_gvec.min().values:.3f}, {Z_gvec.max().values:.3f}]")

    # Plot GVEC geometry with markers
    print(f"GVEC R_gvec shape: {R_gvec.shape}", f"GVEC Z_gvec shape: {Z_gvec.shape}")

    # Sample points for visualisation (every nth point to avoid overcrowding)
    # Show ~20 points per dimension
    sample_rate = max(1, R_gvec.shape[0] // 20)

    # GVEC markers - solid circles
    ax.scatter(
        R_gvec.values[::sample_rate, ::sample_rate],
        Z_gvec.values[::sample_rate, ::sample_rate],
        c="black",
        s=20,
        marker="o",
        alpha=0.8,
        label="GVEC grid points",
    )

    # Plot Culham geometry with markers
    print(
        f"Culham R_culham shape: {R_culham.shape}",
        f"Culham Z_culham shape: {Z_culham.shape}",
    )

    # Culham markers - dashed crosses
    ax.scatter(
        R_culham.values[::sample_rate, ::sample_rate],
        Z_culham.values[::sample_rate, ::sample_rate],
        c="red",
        s=20,
        marker="x",
        alpha=0.8,
        label="Culham grid points",
    )

    ax.set_xlabel("$R/a$")
    ax.set_ylabel("$Z/a$")
    ax.set_title("Geometry Comparison: GVEC vs Culham")
    ax.axis("scaled")
    ax.grid(True, alpha=0.3)

    # Add legend
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"{output_dir}/geometry_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Geometry comparison saved to: {output_dir}/geometry_comparison.png")


def compare_magnetic_field(ds_culham, ds_gvec, output_dir="comparison_plots", skip_r0=True):
    """
    Compare magnetic field between culham and gvec methods with comprehensive analysis.
    skip_r0 : bool
        If True, skip the first point of the tor1 array to avoid plotting the origin.
    """
    print("\n=== Comparing Magnetic Field ===")

    os.makedirs(output_dir, exist_ok=True)

    # Create subplots for comprehensive B field analysis
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle("Magnetic Field Comparison: Culham vs GVEC", fontsize=16)

    # B_norm comparison at mid-plane (pcolor plots)
    nb_dims_culham = len(ds_culham.R_coord.dims)
    nb_dims_gvec = len(ds_gvec.R_coord.dims)
    iphi = 0

    R_coord_culham = ds_culham.R_coord if nb_dims_culham == 2 else ds_culham.R_coord.isel(tor3=iphi)
    Z_coord_culham = ds_culham.Z_coord if nb_dims_culham == 2 else ds_culham.Z_coord.isel(tor3=iphi)
    B_norm_culham = ds_culham.B_norm if nb_dims_culham == 2 else ds_culham.B_norm.isel(tor3=iphi)

    R_coord_gvec = ds_gvec.R_coord if nb_dims_gvec == 2 else ds_gvec.R_coord.isel(tor3=iphi)
    Z_coord_gvec = ds_gvec.Z_coord if nb_dims_gvec == 2 else ds_gvec.Z_coord.isel(tor3=iphi)
    B_norm_gvec = ds_gvec.B_norm if nb_dims_gvec == 2 else ds_gvec.B_norm.isel(tor3=iphi)

    # Plot B_norm for Culham
    im1 = axes[0, 0].pcolormesh(R_coord_culham, Z_coord_culham, B_norm_culham, cmap="viridis")
    axes[0, 0].set_xlabel("$R/a$")
    axes[0, 0].set_ylabel("$Z/a$")
    axes[0, 0].set_title("Culham $\\|B\\|$")
    plt.colorbar(im1, ax=axes[0, 0])
    axes[0, 0].axis("scaled")

    # Plot B_norm for GVEC
    im2 = axes[0, 1].pcolormesh(R_coord_gvec, Z_coord_gvec, B_norm_gvec, cmap="viridis")
    axes[0, 1].set_xlabel("$R/a$")
    axes[0, 1].set_ylabel("$Z/a$")
    axes[0, 1].set_title("GVEC $\\|B\\|$")
    plt.colorbar(im2, ax=axes[0, 1])
    axes[0, 1].axis("scaled")

    # B_norm as function of r for 3 different angles in one common plot
    angles = [0, len(ds_culham.tor2) // 4, len(ds_culham.tor2) // 2]  # 0°, 90°, 180°
    angle_labels = ["θ=0°", "θ=90°", "θ=180°"]
    colors = ["blue", "green", "red"]
    linestyles = ["-", "--", "-."]

    for angle_idx, label, color, ls in zip(angles, angle_labels, colors, linestyles):
        axes[0, 2].plot(
            ds_culham.tor1,
            ds_culham.B_norm.isel(tor2=angle_idx),
            color=color,
            linestyle=ls,
            label=f"Culham {label}",
            linewidth=2,
        )
        axes[0, 2].plot(
            ds_gvec.tor1,
            ds_gvec.B_norm.isel(tor2=angle_idx),
            color=color,
            linestyle="none",
            marker="o",
            markersize=2,
            alpha=0.6,
            label=f"GVEC {label}",
        )

    axes[0, 2].set_xlabel("$r/a$")
    axes[0, 2].set_ylabel("$\\|B\\|$")
    axes[0, 2].set_title("B_norm vs r at different angles")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # B vector components as function of r at different angles
    angles = [0, len(ds_culham.tor2) // 4, len(ds_culham.tor2) // 2]  # 0°, 90°, 180°
    angle_labels = ["θ=0°", "θ=90°", "θ=180°"]
    colors = ["blue", "green", "red"]
    linestyles = ["-", "--", "-."]

    # B^r vs r at different angles
    for angle_idx, label, color, ls in zip(angles, angle_labels, colors, linestyles):
        axes[1, 0].plot(
            ds_culham.tor1,
            ds_culham.B_tor1_contra.isel(tor2=angle_idx),
            color="black",
            linestyle=ls,
            label=f"Culham B^r {label}",
            linewidth=2,
        )
        axes[1, 0].plot(
            ds_gvec.tor1,
            ds_gvec.B_tor1_contra.isel(tor2=angle_idx),
            color=color,
            linestyle="none",
            marker="o",
            markersize=2,
            alpha=0.6,
            label=f"GVEC B^r {label}",
        )

    axes[1, 0].set_xlabel("$r/a$")
    axes[1, 0].set_ylabel("$B^r$")
    axes[1, 0].set_title("B^r vs r at different angles")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # B^θ vs r at different angles
    for angle_idx, label, color, ls in zip(angles, angle_labels, colors, linestyles):
        axes[1, 1].plot(
            ds_culham.tor1,
            ds_culham.B_tor2_contra.isel(tor2=angle_idx),
            color=color,
            linestyle=ls,
            label=f"Culham B^θ {label}",
            linewidth=2,
        )
        axes[1, 1].plot(
            ds_gvec.tor1,
            ds_gvec.B_tor2_contra.isel(tor2=angle_idx),
            color=color,
            linestyle="none",
            marker="o",
            markersize=2,
            alpha=0.6,
            label=f"GVEC B^θ {label}",
        )

    axes[1, 1].set_xlabel("$r/a$")
    axes[1, 1].set_ylabel("$B^θ$")
    axes[1, 1].set_title("B^θ vs r at different angles")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # B^φ vs r at different angles
    for angle_idx, label, color, ls in zip(angles, angle_labels, colors, linestyles):
        axes[1, 2].plot(
            ds_culham.tor1,
            ds_culham.B_tor3_contra.isel(tor2=angle_idx),
            color=color,
            linestyle=ls,
            label=f"Culham B^φ {label}",
            linewidth=2,
        )
        axes[1, 2].plot(
            ds_gvec.tor1,
            ds_gvec.B_tor3_contra.isel(tor2=angle_idx),
            color=color,
            linestyle="none",
            marker="o",
            markersize=2,
            alpha=0.6,
            label=f"GVEC B^φ {label}",
        )

    axes[1, 2].set_xlabel("$r/a$")
    axes[1, 2].set_ylabel("$B^φ$")
    axes[1, 2].set_title("B^φ vs r at different angles")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    # B_norm and components as function of θ at r=a (maximal radius)
    r_max_idx = -1  # r=a
    axes[2, 0].plot(
        ds_culham.tor2,
        ds_culham.B_norm.isel(tor1=r_max_idx),
        "b-",
        label="Culham",
        linewidth=2,
    )
    axes[2, 0].plot(
        ds_gvec.tor2,
        ds_gvec.B_norm.isel(tor1=r_max_idx),
        "r",
        linestyle="none",
        marker="o",
        markersize=2,
        alpha=0.6,
        label="GVEC",
    )
    axes[2, 0].set_xlabel(r"$\theta$")
    axes[2, 0].set_ylabel("$\\|B\\|$")
    axes[2, 0].set_title("B_norm vs θ at r=a")
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    # B_norm and components as function of θ at r=0.5a
    r_half_idx = len(ds_culham.tor1) // 2  # r≈0.5a
    axes[2, 1].plot(
        ds_culham.tor2,
        ds_culham.B_norm.isel(tor1=r_half_idx),
        "b-",
        label="Culham",
        linewidth=2,
    )
    axes[2, 1].plot(
        ds_gvec.tor2,
        ds_gvec.B_norm.isel(tor1=r_half_idx),
        "r",
        linestyle="none",
        marker="o",
        markersize=2,
        alpha=0.6,
        label="GVEC",
    )
    axes[2, 1].set_xlabel(r"$\theta$")
    axes[2, 1].set_ylabel("$\\|B\\|$")
    axes[2, 1].set_title("B_norm vs θ at r=0.5a")
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)

    # B vector components as function of θ at r=a
    axes[2, 2].plot(
        ds_culham.tor2,
        ds_culham.B_tor1_contra.isel(tor1=r_max_idx),
        "b-",
        label="Culham B^r",
        linewidth=2,
    )
    axes[2, 2].plot(
        ds_gvec.tor2,
        ds_gvec.B_tor1_contra.isel(tor1=r_max_idx),
        "r",
        linestyle="--",
        alpha=0.6,
        label="GVEC B^r",
    )
    axes[2, 2].plot(
        ds_culham.tor2,
        ds_culham.B_tor2_contra.isel(tor1=r_max_idx),
        "g-",
        label="Culham B^θ",
        linewidth=2,
    )
    axes[2, 2].plot(
        ds_gvec.tor2,
        ds_gvec.B_tor2_contra.isel(tor1=r_max_idx),
        "r",
        linestyle="--",
        alpha=0.6,
        label="GVEC B^θ",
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


def compare_densities(ds_culham, ds_gvec, output_dir="comparison_plots"):
    """
    Compare density profiles between culham and gvec methods.
    """
    print("\n=== Comparing Densities ===")

    os.makedirs(output_dir, exist_ok=True)

    _, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Average densities
    N_sp_meantor2_culham = np.mean(ds_culham.density_sptor2D, axis=2)
    N_sp_meantor2_gvec = np.mean(ds_gvec.density_sptor2D, axis=2)

    # Plot densities for each species
    for species in N_sp_meantor2_culham.species.values:
        axes[0, 0].plot(
            ds_culham.tor1,
            N_sp_meantor2_culham.sel(species=species),
            "b-",
            label=f"Culham {species}",
            linewidth=2,
        )
        axes[0, 0].plot(
            ds_gvec.tor1,
            N_sp_meantor2_gvec.sel(species=species),
            "r--",
            label=f"GVEC {species}",
            linewidth=2,
        )

    axes[0, 0].set_xlabel("$r/a$")
    axes[0, 0].set_ylabel(r"$<N_s>_\theta$")
    axes[0, 0].set_title("Density Profiles")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Temperatures
    T_sp_meantor2_culham = np.mean(ds_culham.temperature_sptor2D, axis=2)
    T_sp_meantor2_gvec = np.mean(ds_gvec.temperature_sptor2D, axis=2)

    for species in T_sp_meantor2_culham.species.values:
        axes[0, 1].plot(
            ds_culham.tor1,
            T_sp_meantor2_culham.sel(species=species),
            "b-",
            label=f"Culham {species}",
            linewidth=2,
        )
        axes[0, 1].plot(
            ds_gvec.tor1,
            T_sp_meantor2_gvec.sel(species=species),
            "r--",
            label=f"GVEC {species}",
            linewidth=2,
        )

    axes[0, 1].set_xlabel("$r/a$")
    axes[0, 1].set_ylabel(r"$<T_s>_\theta$")
    axes[0, 1].set_title("Temperature Profiles")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Parallel velocities
    Upar_sp_meantor2_culham = np.mean(ds_culham.Upar_sptor2D, axis=2)
    Upar_sp_meantor2_gvec = np.mean(ds_gvec.Upar_sptor2D, axis=2)

    for species in Upar_sp_meantor2_culham.species.values:
        axes[1, 0].plot(
            ds_culham.tor1,
            Upar_sp_meantor2_culham.sel(species=species),
            "b-",
            label=f"Culham {species}",
            linewidth=2,
        )
        axes[1, 0].plot(
            ds_gvec.tor1,
            Upar_sp_meantor2_gvec.sel(species=species),
            "r--",
            label=f"GVEC {species}",
            linewidth=2,
        )

    axes[1, 0].set_xlabel("$r/a$")
    axes[1, 0].set_ylabel(r"$<U_{\parallel,s}>_\theta$")
    axes[1, 0].set_title("Parallel Velocity Profiles")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Safety factor
    axes[1, 1].plot(ds_culham.tor1, ds_culham.safety_factor_tor1, "b-", label="Culham", linewidth=2)
    axes[1, 1].plot(ds_gvec.tor1, ds_gvec.safety_factor_tor1, "r--", label="GVEC", linewidth=2)
    axes[1, 1].set_xlabel("$r/a$")
    axes[1, 1].set_ylabel("$q$")
    axes[1, 1].set_title("Safety Factor")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/density_profiles_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Density profiles comparison saved to: {output_dir}/density_profiles_comparison.png")


def compare_electric_potential(
    ds_culham,
    ds_potential_culham,
    ds_gvec,
    ds_potential_gvec,
    output_dir="comparison_plots",
):
    """
    Compare electric potential between culham and gvec methods.
    """
    print("\n=== Comparing Electric Potential ===")

    os.makedirs(output_dir, exist_ok=True)

    _, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Electric potential comparison
    potential_1D_culham = ds_potential_culham.electrostatic_potential_tor2D[:, 0]
    potential_1D_gvec = ds_potential_gvec.electrostatic_potential_tor2D[:, 0]

    axes[0].plot(ds_culham.tor1, potential_1D_culham, "b-", label="Culham", linewidth=2)
    axes[0].plot(ds_gvec.tor1, potential_1D_gvec, "r--", label="GVEC", linewidth=2)
    axes[0].set_xlabel("$r/a$")
    axes[0].set_ylabel("$\\phi$")
    axes[0].set_title("Electric Potential")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Difference plot
    potential_diff = potential_1D_gvec - potential_1D_culham
    axes[1].plot(ds_culham.tor1, potential_diff, "g-", linewidth=2)
    axes[1].set_xlabel("$r/a$")
    axes[1].set_ylabel("$\\Delta\\phi$ (GVEC - Culham)")
    axes[1].set_title("Potential Difference")
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color="k", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/electric_potential_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Electric potential comparison saved to: {output_dir}/electric_potential_comparison.png")


def main():
    """
    Compare the equilibria generated by the culham and gvec methods.

    Parameters:
    -----------
    load_existing : bool
        If True, try to load existing equilibria. If False or loading fails, generate new ones.
    """
    # Hardcoded values
    # case_name = "circular"
    case_name = "culham"
    input_file = Path(f"input_examples/input_paramsTokamAxi_{case_name}.yaml")
    output_dir = f"comparison_plots_{case_name}"
    prefix = "equilibrium"
    load_existing = False

    print(f"Comparing equilibria for input file: {input_file}")
    print(f"Output directory: {output_dir}")
    print(f"Load existing equilibria: {load_existing}")

    if load_existing:
        # Try to load existing equilibria
        ds_culham, _, _ = load_equilibrium("culham", prefix)
        ds_gvec, _, _ = load_equilibrium("gvec", prefix)

        # If loading failed for either, generate them
        if ds_culham is None or ds_gvec is None:
            print("Some equilibria could not be loaded, generating missing ones...")
            if ds_culham is None:
                ds_culham, _, _ = generate_equilibrium(input_file, "culham", prefix)
            if ds_gvec is None:
                ds_gvec, _, _ = generate_equilibrium(input_file, "gvec", prefix)
    else:
        # Generate new equilibria
        ds_culham, _, _ = generate_equilibrium(input_file, "culham", prefix)
        ds_gvec, _, _ = generate_equilibrium(input_file, "gvec", prefix)

    # Create comparison plots
    compare_geometry(ds_culham, ds_gvec, output_dir)
    compare_magnetic_field(ds_culham, ds_gvec, output_dir)

    print("\n=== Comparison Complete ===")
    print("All comparison plots saved to: {output_dir}/")


if __name__ == "__main__":
    main()
