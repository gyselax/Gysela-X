# SPDX-License-Identifier: MIT

"""
Created on 2025-01-03

 This python script create the initial file that is needed
 to run Gysela-X++ for the TokamAxi geometry.

@author: P. Donnel & V. Grandgirard
"""

from argparse import ArgumentParser
from pathlib import Path

import xarray as xr
import h5py
import sys

# adding the parent directory to
# the sys.path.
sys.path.append(Path(__file__).parent.parent)

from utils.function_utils import write_exports, write_input_files
import initialisation.init_culham_magnetconfig as init_magnetconfig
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
        default=Path("input_examples/input_paramsTokamAxi_culham.yaml"),
        type=Path,
        help="input YAML file (default: input_paramsTokamAxi_culham.yaml)",
    )
    parser.add_argument(
        "-o",
        "--output_file",
        action="store",
        nargs="?",
        default=Path("GyselaX_io.h5"),
        type=Path,
        help="output NetCDF or HDF5 file (default: GyselaX_io.h5)",
    )
    parser.add_argument("-p", "--plots", action="store_true", help="Activate plots")
    parser.add_argument(
        "-g",
        "--geometry",
        choices=["culham", "gvec"],
        default="culham",
        help="Choose geometry solver: culham (default) or gvec",
    )
    args = parser.parse_args()

    input_YAMLfile = args.input_file
    output_file = args.output_file
    plot_bool = args.plots
    geometry_choice = args.geometry
    export_names = [
        "density_sptor2D",
        "temperature_sptor2D",
        "Upar_sptor2D",
        "electrostatic_potential_tor2D",
        "fdistribu_sptor2Dv2D",
        "time_saved",
    ]

    # Compute the magnetic configuration
    input_YAMLfilename = input_YAMLfile.name
    print(f"Read {input_YAMLfilename}")

    # Set geometry choice in the module
    if geometry_choice == "gvec":
        # Force GVEC usage if requested
        init_magnetconfig.GVEC_AVAILABLE = True
        print("Forcing GVEC geometry usage")
    elif geometry_choice == "culham":
        # Force Culham usage
        init_magnetconfig.GVEC_AVAILABLE = False
        print("Using Culham geometry")
    else:
        raise ValueError("Invalid geometry choice. Please choose culham or gvec.")

    ds_info = init_magnetconfig.init_culham_magnetconfig(input_YAMLfile)
    ds_magnetconf = xr.merge(ds_info)

    # Compute the initial electric potential perturbation
    da_potential, da_density_fluct = init_potential.perturbation_initialisation(ds_magnetconf, input_YAMLfile)

    # Compute the initial distribution function
    ds_fdistribu = init_fdistribu.init_Maxwellian(ds_magnetconf, da_density_fluct)

    # Concatenate the different parts
    ds_gysela = xr.merge([ds_magnetconf, ds_fdistribu])
    ds_gysela["electrostatic_potential_tor2D"] = da_potential

    write_exports(ds_gysela, export_names, filename=output_file.name, other_ds=None)
    write_input_files(ds_gysela, export_names, output_filename=output_file.name)

    # Plot if plot_bool is True
    if plot_bool:
        plotting.plot_poloidalCSprofiles(ds_magnetconf)
        plotting.plot_culham_geometry(ds_magnetconf)
        plotting.plot_magnetic_field(ds_magnetconf)
        plotting.plot_electric_potential(ds_magnetconf, da_potential)
        plotting.plot_density_perturbation(ds_magnetconf, da_density_fluct)
    # --> Saving in NetCDF file
    print(f"--> Save NetCDF file {output_file.name}")
    # VG#ds_gysela.to_netcdf( path=output_file, mode='w', engine='h5netcdf' );
    # ds_gysela.to_netcdf( path=output_file, mode='w', engine='netcdf4' );
    with h5py.File(output_file, "r+") as f:
        for name, dataset in f.items():
            if "DIMENSION_LIST" in dataset.attrs:
                del dataset.attrs["DIMENSION_LIST"]
