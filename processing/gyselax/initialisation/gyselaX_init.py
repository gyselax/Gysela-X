# SPDX-License-Identifier: MIT

"""
Created on 2025-01-03

 This python script create the initial file that is needed
 to run Gysela-X++ for the TokamAxi geometry.

@author: P. Donnel & V. Grandgirard
"""

import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
from yaml.loader import SafeLoader

from gyselax.initialisation import init_distribution_function as init_fdistribu
from gyselax.initialisation import init_electric_potential as init_potential
from gyselax.initialisation import init_magnetconfig
from gyselax.initialisation import plotting_initial_state as plotting
from gyselax.utils.function_utils import (
    align_chunks,
    save_xarray_dataset,
    save_xarray_dataset_localcluster,
    save_xarray_dataset_threads,
)

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def setup_init_parser(parser):
    """Setup the parser for the initialisation command."""
    parser.add_argument(
        "-i",
        "--input_file",
        action="store",
        nargs="?",
        default=Path(__file__).parent / "input_examples" / "init_TokamAxi_RH_small.yaml",
        type=Path,
        help="input YAML file (default: init_TokamAxi_RH_small.yaml)",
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
    parser.add_argument(
        "-m",
        "--memory",
        action="store",
        default="16GB",
        type=str,
        help="Memory limit to impose during computation when localcluster is chosen (default: 16GB)",
    )
    parser.add_argument(
        "--local-cluster",
        action="store_true",
        help="Use Dask LocalCluster for memory management (default: False). Helpful when using the threaded scheduler gives an OOM even with 1 thread and a small chunk size. If true, Nanny will monitor the memory usage of the workers and restart them if they exceed the specified memory limit.",
    )
    parser.add_argument(
        "-t",
        "--threads",
        action="store",
        default=2,
        type=int,
        help="Number of threads to impose during computation (default: 2)",
    )
    parser.add_argument(
        "-c",
        "--chunk_size",
        action="store",
        default=128,
        type=int,
        help="Chunk size for tor1",
    )


def main(args=None):
    """Main function for initialisation."""
    if args is None:
        parser = ArgumentParser(description="Initialisation of GyselaX")
        setup_init_parser(parser)
        args = parser.parse_args()
        if args.memory != "16GB" and not args.local_cluster:
            parser.error("The --memory (-m) constraint will only be imposed if --local-cluster is also specified.")
    threads = args.threads
    max_mem = args.memory
    chunk_size = args.chunk_size

    input_YAMLfile = args.input_file
    output_folder = args.output_folder

    # Reading of the arguments
    print(f"Read {input_YAMLfile.name}")

    # Define the suffix of the files that will be saved
    output_suffix = ".nc" if args.format_files == "NetCDF" else ".h5"

    output_folder.mkdir(parents=True, exist_ok=True)  # Create folder if it doesn't exist

    plot_bool = args.plots

    with open(input_YAMLfile, encoding="utf-8") as file:
        data = yaml.load(file, Loader=SafeLoader)
    mesh_data = data.get("Mesh", {})
    has_tor3 = "npts_tor3" in mesh_data

    if not has_tor3:
        chunks = {"species": 2, "tor1": chunk_size, "tor2": 64, "vpar": 64, "mu": 32}  # 256MB
    else:
        chunks = {"species": 1, "tor1": chunk_size, "tor2": 16, "tor3": 16, "vpar": 32, "mu": 32}  # 256MB

    # Verify chunks' alignment
    chunks = align_chunks(mesh_data, chunks)
    chunk_size = chunks["tor1"]

    # Compute the magnetic configuration
    [
        ds_mesh,
        ds_species_info,
        ds_fluidmoments,
        ds_radialprofiles,
        ds_geometry,
        ds_magnetfield,
    ] = init_magnetconfig.init_all(input_YAMLfile, args.geometry, chunks=chunks)
    ds_magnetconfig = xr.merge([ds_mesh, ds_species_info, ds_radialprofiles, ds_geometry, ds_magnetfield])

    ds_magnetconfig = ds_magnetconfig.chunk({k: v for k, v in chunks.items() if k in ds_magnetconfig.dims})

    # Compute the initial electric potential perturbation
    da_potential, da_density_fluct = init_potential.perturbation_initialisation(
        ds_magnetconfig, ds_fluidmoments, input_YAMLfile
    )

    da_potential = da_potential.chunk({k: v for k, v in chunks.items() if k in da_potential.dims})
    da_density_fluct = da_density_fluct.chunk({k: v for k, v in chunks.items() if k in da_density_fluct.dims})

    ds_fluidmoments["density"] = ds_fluidmoments["density"] + da_density_fluct

    ds_diags = ds_fluidmoments
    ds_diags["time_init"] = 0.0

    # Compute the initial distribution function
    ds_fdistribu = init_fdistribu.init_Maxwellian(ds_magnetconfig, ds_fluidmoments, da_density_fluct, chunks=chunks)
    ds_fdistribu["iter_glob"] = np.int64(0)
    ds_fdistribu["time_fdistribu"] = 0.0
    ds_fdistribu["restart_number"] = np.int64(0)
    ds_fdistribu["id_diag"] = np.int64(0)
    ds_fdistribu["id_fdistribu"] = np.int64(0)

    # Plot if plot_bool is True
    if plot_bool:
        plotting.plot_init_profiles(ds_magnetconfig, ds_fluidmoments, output_folder)
        plotting.plot_magnetic_geometry(ds_magnetconfig, output_folder)
        plotting.plot_magnetic_field(ds_magnetconfig, output_folder)
        plotting.plot_electrostatic_potential(ds_magnetconfig, da_potential, output_folder)
        plotting.plot_density_perturbation(ds_magnetconfig, da_density_fluct, output_folder)

    # Rename density, temperature, Upar in GyselaX_initconfig
    ds_diags = ds_diags.rename(
        {
            "density": "density_init",
            "temperature": "temperature_init",
            "Upar": "Upar_init",
        }
    )

    # --> Saving of the files required for a GyselaX initialisation
    output_initconfig_file = output_folder / f"GyselaX_initconfig{output_suffix}"
    save_xarray_dataset(ds_magnetconfig.compute(), output_initconfig_file)
    save_xarray_dataset(ds_diags.compute(), output_initconfig_file, update=True)
    output_fdistribu_file = output_folder / f"GyselaX_fdistribu_d00000{output_suffix}"
    if args.local_cluster:
        # Use if the threaded scheduler gives an OOM
        save_xarray_dataset_localcluster(ds_fdistribu, output_fdistribu_file, threads=threads, max_mem=max_mem)
    else:
        # No overhead compared to dask.LocalCluster: better performance but no memory management
        save_xarray_dataset_threads(ds_fdistribu, output_fdistribu_file, threads=threads)


if __name__ == "__main__":
    main()
