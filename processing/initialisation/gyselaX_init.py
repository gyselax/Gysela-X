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
import netCDF4
import os
import sys
import time

# getting the name of the directory
# where the this file is present.
current = os.path.dirname(os.path.realpath(__file__))

# Getting the parent directory name
# where the current directory is present.
parent = os.path.dirname(current)

# adding the parent directory to
# the sys.path.
sys.path.append(parent)

import init_culham_magnetconfig as init_magnetconfig
import init_distribution_function as init_fdistribu
import init_electric_potential as init_potential
import plotting_initial_state as plotting

from utils.function_utils import write_exports
from utils.function_utils import write_input_files

if __name__ == '__main__':
    parser = ArgumentParser(description="Initialisation of GyselaX")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default=Path('input_examples/input_paramsTokamAxi_culham.yaml'),
                        type=Path,
                        help='input YAML file (default: input_paramsTokamAxi_culham.yaml)')
    parser.add_argument('-o','--output_file',
                        action='store',
                        nargs='?',
                        default=Path('input_gyselax.h5'),
                        type=Path,
                        help='output NetCDF or HDF5 file (default: input_gyselax.h5)')
    parser.add_argument('-p','--plots',
                        action='store_true',
                        help='Activate plots')
    parser.add_argument('-e','--exports',
                        action='store',
                        nargs='?',
                        default=Path('export_examples/exports.yaml'),
                        help='export specifications YAML file (default: export_examples/exports.yaml)')
    args = parser.parse_args()

    input_YAMLfile = args.input_file
    exports_YAMLfile = args.exports
    output_file = args.output_file
    plot_bool = args.plots

    # Compute the magnetic configuration
    input_YAMLfilename = input_YAMLfile.name
    print("Read {}".format(input_YAMLfilename))
    [ds_mesh, ds_species_info, ds_init_radialprofiles, 
     ds_culham_geometry, ds_magnetfield] = init_magnetconfig.init_culham_magnetconfig(input_YAMLfile)
    ds_magnetconf = xr.merge([ds_mesh, ds_species_info, ds_init_radialprofiles, ds_culham_geometry, ds_magnetfield])

        
    # Compute the initial distribution function
    ds_fdistribu = init_fdistribu.init_Maxwellian(ds_magnetconf)
    
    # Compute the initial electric potential
    ds_potential = init_potential.GAM_initialisation(ds_magnetconf,input_YAMLfile)
    
    # Concatenate the different parts
    ds_gysela = xr.merge([ds_magnetconf, ds_fdistribu, ds_potential])
    
    write_exports(
        ds_gysela,
        exports_YAMLfile,
        filename=output_file.name,
        other_ds=None
    )
    write_input_files(ds_gysela, exports_YAMLfile, output_filename=output_file.name)
    
    #--> Saving in NetCDF file
    print('--> Save NetCDF file {}'.format(output_file.name))
    #VG#ds_gysela.to_netcdf( path=output_file, mode='w', engine='h5netcdf' );
    # ds_gysela.to_netcdf( path=output_file, mode='w', engine='netcdf4' ); 
    with h5py.File(output_file, "r+") as f:
        for name, dataset in f.items():
            if 'DIMENSION_LIST' in dataset.attrs:
                del dataset.attrs['DIMENSION_LIST']
