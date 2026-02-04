# SPDX-License-Identifier: MIT

"""
Created on 2025-01-03

 This python script create the initial file that is needed
 to run Gysela-X++ for the TokamAxi geometry.

@author: P. Donnel & V. Grandgirard
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import xarray as xr
import sys

# adding the parent directory to
# the sys.path.
sys.path.append(Path(__file__).parent.parent)

from utils.function_utils import save_xarray_dataset
import initialisation.init_magnetconfig as init_magnetconfig
import initialisation.init_distribution_function as init_fdistribu
import initialisation.init_electric_potential as init_potential
import initialisation.plotting_initial_state as plotting

if __name__ == "__main__":
    parser = ArgumentParser(description="Initialisation of GyselaX")
    parser.add_argument(
        "-i",
        "--input_file",
        action="store",
        nargs="?",
        default=Path("input_examples/init_TokamAxi_culham.yaml"),
        type=Path,
        help="input YAML file (default: init_TokamAxi_culham.yaml)",
    )
    parser.add_argument(
        "-g",
        "--geometry",
        choices=["culham", "gvec"],
        default="culham",
        help="Choose geometry solver: culham (default) or gvec",
    )
    parser.add_argument(
        "-f",
        "--format_files",
        choices=["NetCDF", "HDF5"],
        default="NetCDF",
        help="output NetCDF or HDF5 files (default: NetCDF)",
    )
    parser.add_argument(
        "-o",
        "--output_folder",
        action="store",
        nargs="?",
        default=Path("."),
        type=Path,
        help="Folder to save the initialisation files ",
    )
    parser.add_argument("-p", "--plots", action="store_true", help="Activate plots")
    args = parser.parse_args()

    # Reading of the arguments
    input_YAMLfile = args.input_file
    print(f"Read {input_YAMLfile.name}")

    geometry_choice = args.geometry
    # --> Set geometry choice in the module
    if geometry_choice == "gvec":
        # - Force GVEC usage if requested
        init_magnetconfig.GVEC_AVAILABLE = True
        print("Forcing GVEC geometry usage")
    elif geometry_choice == "culham":
        # - Force Culham usage
        init_magnetconfig.GVEC_AVAILABLE = False
        print("Using Culham geometry")
    else:
        raise ValueError("Invalid geometry choice. Please choose culham or gvec.")

    # Define the suffix of the files that will be saved
    format_files = args.format_files
    output_suffix = ".nc" if args.format_files == "NetCDF" else ".h5"

    output_folder = args.output_folder
    output_folder.mkdir(parents=True, exist_ok=True)  # Create folder if it doesn't exist

    plot_bool = args.plots

    # Compute the magnetic configuration
    [
        ds_mesh,
        ds_species_info,
        ds_fluidmoments,
        ds_radialprofiles,
        ds_geometry,
        ds_magnetfield,
    ] = init_magnetconfig.init_all(input_YAMLfile)
    ds_magnetconfig = xr.merge([ds_mesh, ds_species_info, ds_radialprofiles, ds_geometry, ds_magnetfield])

    # Compute the initial electric potential perturbation
    da_potential, da_density_fluct = init_potential.perturbation_initialisation(
        ds_magnetconfig, ds_fluidmoments, input_YAMLfile
    )
    ds_diags = ds_fluidmoments
    ds_diags["electrostatic_potential"] = da_potential
    ds_diags["iter_diags"] = np.int64(0)
    ds_diags["time_diags"] = 0.0

    # Compute the initial distribution function
    ds_fdistribu = init_fdistribu.init_Maxwellian(ds_magnetconfig, ds_fluidmoments, da_density_fluct)
    ds_fdistribu["iter_glob"] = np.int64(0)
    ds_fdistribu["time_fdistribu"] = 0.0
    ds_fdistribu["nb_restart"] = np.int32(0)
    ds_fdistribu["iter_fdistribu"] = np.int64(0)

    # Plot if plot_bool is True
    if plot_bool:
        plotting.plot_init_profiles(ds_magnetconfig, ds_fluidmoments, output_folder)
        plotting.plot_magnetic_geometry(ds_magnetconfig, output_folder)
        plotting.plot_magnetic_field(ds_magnetconfig, output_folder)
        plotting.plot_electrostatic_potential(ds_magnetconfig, da_potential, output_folder)
        plotting.plot_density_perturbation(ds_magnetconfig, da_density_fluct, output_folder)

    # --> Saving of the files required for a GyselaX initialisation
    output_initconfig_file = output_folder / f"GyselaX_initconfig{output_suffix}"
    save_xarray_dataset(ds_magnetconfig, output_initconfig_file)
    output_diags_file = output_folder / f"GyselaX_d00000{output_suffix}"
    save_xarray_dataset(ds_diags, output_diags_file)
    output_fdistribu_file = output_folder / f"GyselaX_fdistribu_d00000{output_suffix}"
    save_xarray_dataset(ds_fdistribu, output_fdistribu_file)
