# SPDX-License-Identifier: MIT

"""
Created on 2023-11-23

 This python script initialise the distribution function that
 will be read by GYSELA

@author: P. Donnel & V. Grandgirard
"""

import h5py
import os
import matplotlib.pyplot as plt
import numpy as np
import sys
import time
import xarray as xr
import yaml

from argparse import ArgumentParser
from pathlib import Path
from yaml.loader import SafeLoader

import utils.function_utils as fut

import xarray as xr
import matplotlib.pyplot as plt

def list_2d_variables(ds):
    var_2d = [var for var in ds.data_vars if len(ds[var].shape) == 2]
    return var_2d


#VG## Plot each 2D variable
#VG#for var_name in variables_2d:
#VG#    var_data = data[var_name]
#VG#    var_data.plot()
#VG#    plt.title(var_name)
#VG#    plt.show()

if __name__ == '__main__':
    parser = ArgumentParser(description="Plot 2D variables")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default=Path('GyselaX_restart_00000.nc'),
                        type=Path,
                        required=False,
                        help='NetCDF or HDF5 file containing the distribution function')
    parser.add_argument('--keys', action='store_true',help='List the dataset contained in the input file')
    parser.add_argument('-d','--dataset',
                        action='store',
                        nargs='?',
                        default='electrostatic_potential',
                        type=str,
                        help='Name of the dataset to plot')
    parser.add_argument('-o','--output',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='output PNG filename for the plot')

    args = parser.parse_args()

    # Read the input file
    input_file = args.input_file
    dataset_name = args.dataset

    # Create the Xarray
    ds_gysela = fut.create_Xarray_from_hdf5_restartfile( input_file )
    
    if args.keys:
      variables_2d = list_2d_variables(ds_gysela)
      print("2D Variables:", variables_2d)
      sys.exit()

    # Read the output file name
    if args.output is None:
      figname = '{}_{}.png'.format(input_file.stem, dataset_name)
    else:
      figname = args.output

    ds_select = ds_gysela[dataset_name]
    ax = plt.axes()
    ds_select.plot()
    print('--> Figure saved in: {}'.format(figname))
    plt.savefig(figname)
