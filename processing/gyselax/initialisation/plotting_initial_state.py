# SPDX-License-Identifier: MIT

"""
Created on 2023-11-17

 Contains functions to plot the initial magnetic configuration for the TokamAxi geometry
  - mesh
  - magnetic field
  - fluid moments

@author: P. Donnel & V. Grandgirard
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm


def plot_init_profiles(ds_magnetconf, ds_fluidmoments, save_folder="."):
    """
    Plot initial radial profiles:
     - safety factor
     - averaged pressure
     - averaged density, parallel velocity and temperature
    """

    # Set up the figure and axes for the three plots
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))

    # Safety factor
    ds_magnetconf.safety_factor_tor1.plot(ax=axs[0][0], marker="o", linestyle="-")
    axs[0][0].set_xlabel("$r/a$")
    axs[0][0].set_ylabel("$q$")

    # Averaged pressure
    ds_magnetconf.pressure_tor1.plot(ax=axs[0][1], marker="o", linestyle="-", color="orange")
    axs[0][1].set_xlabel("$r/a$")
    axs[0][1].set_ylabel("averaged pressure")

    # Densities
    # Average over tor2 and tor3 (if present) dimensions
    dims_to_average = [dim for dim in ds_fluidmoments.density_equil.dims if dim not in ["species", "tor1"]]
    N_sp_meantor2 = ds_fluidmoments.density_equil.mean(dim=dims_to_average)
    N_sp_meantor2.plot(ax=axs[1][0], x="tor1", hue="species", marker="o")
    axs[1][0].set_ylabel(r"$<N_s>_\theta$")

    # Parallel velocity
    # Average over tor2 and tor3 (if present) dimensions
    dims_to_average = [dim for dim in ds_fluidmoments.parallel_momentum_equil.dims if dim not in ["species", "tor1"]]
    Upar_sp_meantor2 = ds_fluidmoments.parallel_momentum_equil.mean(dim=dims_to_average)
    Upar_sp_meantor2.plot(ax=axs[1][1], x="tor1", hue="species", marker="o")
    axs[1][1].set_xlabel("$r/a$")
    axs[1][1].set_ylabel(r"$<U_{\parallel,s}>_\theta$")

    # Temperature
    # Average over tor2 and tor3 (if present) dimensions
    dims_to_average = [dim for dim in ds_fluidmoments.temperature_equil.dims if dim not in ["species", "tor1"]]
    T_sp_meantor2 = ds_fluidmoments.temperature_equil.mean(dim=dims_to_average)
    T_sp_meantor2.plot(ax=axs[1][2], x="tor1", hue="species", marker="o")
    axs[1][2].set_xlabel("$r/a$")
    axs[1][2].set_ylabel(r"$<T_{s}>_\theta$")

    # Adjust layout
    plt.tight_layout()
    fig_name = f"{save_folder}/fig_input_profiles.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)


def plot_magnetic_geometry(ds_magnetconf, save_folder="."):
    """
    Plot the geometry of the magnetic configuration
    """

    N_surf = 10  # Number of surfaces to be plotted
    nb_grid_tor1 = ds_magnetconf.sizes["tor1"]
    delta_Nr = nb_grid_tor1 // N_surf

    # Create an array of surface indices
    surface_indices = np.arange(1, N_surf + 1) * delta_Nr

    # Use .isel() to select the relevant slices for R and Z
    nb_dims = len(ds_magnetconf.R_coord.dims)
    iphi = 0  # Fix toroidal direction to phi=0 if 3D geometry
    R_vec = (
        ds_magnetconf.R_coord.isel(tor1=surface_indices)
        if nb_dims == 2
        else ds_magnetconf.R_coord.isel(tor1=surface_indices, tor3=iphi)
    )
    Z_vec = (
        ds_magnetconf.Z_coord.isel(tor1=surface_indices)
        if nb_dims == 2
        else ds_magnetconf.Z_coord.isel(tor1=surface_indices, tor3=iphi)
    )

    # Prepare color values
    colors = np.repeat(surface_indices / nb_grid_tor1, R_vec.shape[1])

    # Prepare for plotting
    fig = plt.figure(num=0, figsize=(6, 6))
    ax0 = fig.add_subplot(111)
    ax0.scatter(R_vec.values.flatten(), Z_vec.values.flatten(), c=cm.plasma(colors.flatten()))
    ax0.axis("scaled")
    ax0.set_xlabel("$R/\\rho_{ref}$")
    ax0.set_ylabel("$Z/\\rho_{ref}$")
    ax0.set_title("Geometry")

    # Adjust layout
    plt.tight_layout()
    fig_name = f"{save_folder}/fig_geometry.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)


def plot_magnetic_field(ds_magnetconf, save_folder="."):
    """
    Plot magnetic field information (dpsi/dr, current, norm)
    """

    # Set up the figure and axes for the three plots
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    # Plot 1: dPsidr_tor1 as a function of tor1
    ds_magnetconf.dPsidr_tor1.plot(ax=axs[0], marker="o", linestyle="-")
    axs[0].set_xlabel("tor1")
    axs[0].set_ylabel("dPsidr_tor1")
    axs[0].set_title("dPsidr_tor1 vs tor1")
    axs[0].grid()

    # Plot 2: current_tor1 as a function of tor1
    ds_magnetconf.current_tor1.plot(ax=axs[1], marker="o", linestyle="-", color="orange")
    axs[1].set_xlabel("tor1")
    axs[1].set_ylabel("current_tor1")
    axs[1].set_title("current_tor1 vs tor1")
    axs[1].grid()

    # Plot 3: Colormesh of B_norm using R_coord and Z_coord
    nb_dims = len(ds_magnetconf.R_coord.dims)
    iphi = 0
    R_coord = ds_magnetconf.R_coord if nb_dims == 2 else ds_magnetconf.R_coord.isel(tor3=iphi)
    Z_coord = ds_magnetconf.Z_coord if nb_dims == 2 else ds_magnetconf.Z_coord.isel(tor3=iphi)
    B_norm = ds_magnetconf.B_norm if nb_dims == 2 else ds_magnetconf.B_norm.isel(tor3=iphi)
    c = axs[2].pcolormesh(R_coord, Z_coord, B_norm, cmap="viridis")
    axs[2].set_xlabel("$R/\\rho_{ref}$")
    axs[2].set_ylabel("$Z/\\rho_{ref}$")
    axs[2].set_title(r"$\|B\|/B_0$")
    fig.colorbar(c, ax=axs[2], label="B_norm")

    # Adjust layout
    plt.tight_layout()
    fig_name = f"{save_folder}/fig_magnetic_field.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)


def plot_electrostatic_potential(ds_magnetconf, da_potential, save_folder="."):
    """
    Plot the electric potential of the Culham magnetic configuration
    """

    # Set up the figure and axes for the three plots
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    potential_2D = da_potential.data

    potential_1D = potential_2D[:, 0]
    tor1 = ds_magnetconf["tor1"]

    # Plot 1: potential in as function of tor1
    ax.plot(tor1, potential_1D)
    ax.set_xlabel("tor1")
    ax.set_ylabel("$\\phi$")
    ax.set_title("electric potential")
    ax.grid()

    # Adjust layout
    plt.tight_layout()
    fig_name = f"{save_folder}/fig_electric_potential.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)


def plot_density_perturbation(ds_magnetconf, da_density_fluct, save_folder="."):

    # Set up the figure and axes for the three plots
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # Plot 1: Colormesh of delta n using R_coord and Z_coord
    nb_dims_coord = len(ds_magnetconf.R_coord.dims)
    nb_dims_deltan = len(da_density_fluct.isel(species=1).dims)
    iphi = 0
    R_coord = ds_magnetconf.R_coord if nb_dims_coord == 2 else ds_magnetconf.R_coord.isel(tor3=iphi)
    Z_coord = ds_magnetconf.Z_coord if nb_dims_coord == 2 else ds_magnetconf.Z_coord.isel(tor3=iphi)
    delta_n = da_density_fluct.isel(species=1) if nb_dims_deltan == 2 else da_density_fluct.isel(species=1, tor3=iphi)
    c = ax.pcolormesh(R_coord, Z_coord, delta_n, cmap="viridis")
    ax.set_xlabel("$R/\\rho_{ref}$")
    ax.set_ylabel("$Z/\\rho_{ref}$")
    ax.set_title(r"$\Delta n$")
    fig.colorbar(c, ax=ax, label="delta_n")

    # Adjust layout
    plt.tight_layout()
    fig_name = f"{save_folder}/fig_density_perturbation.png"
    fig.savefig(fig_name)
    print("Figure saved: " + fig_name)
