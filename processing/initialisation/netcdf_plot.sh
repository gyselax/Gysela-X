#!/usr/bin/env python3

# SPDX-License-Identifier: MIT

"""
Created on 2025-01-03

 Plot variables from NetCDF file

@author: V. Grandgirard
"""

from argparse import ArgumentParser
from pathlib import Path

import os
import sys
import time

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import xarray as xr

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

if __name__ == '__main__':
    parser = ArgumentParser(description="Plot variable contained in NetCDF file")
    parser.add_argument('input_file',
                        type=Path,
                        help='input NETCDF file')
    parser.add_argument('-d','--data',
                        action='store',
                        nargs='?',
                        type=str,
                        help='data variable to plot')
    parser.add_argument('-o','--output_file',
                        action='store',
                        nargs='?',
                        type=Path,
                        help='output .png file to store the figure')
    parser.add_argument('-c','--coords',
                        action='store_true',
                        help='Give the list of coordinates')
    parser.add_argument('-v','--vars',
                        action='store_true',
                        help='Give the list of the variables')
    args = parser.parse_args()

    input_file = args.input_file
    output_file = args.output_file
    str_data = args.data
    plot_coords = args.coords
    plot_variables = args.vars

    ds_read = xr.open_dataset(input_file)
    data_vars = ds_read.data_vars
    if (str_data is not None):
        if (str_data not in data_vars):
            print("Error: The variable {} does not exist ".format(str_data))
        else:
            data = ds_read[str_data]
            print(data)
            fig, axs = plt.subplots(1, 1, figsize=(6, 6))

            # Determine the plot type based on coordinates
            iphi = 2   # Fix toroidal direction to phi=0 if 3D geometry
            data = data.isel(tor3=iphi) if 'tor3' in data.coords else data
            if list(data.coords) == ['tor1', 'species']:
                data.plot(ax=axs, x='tor1', hue='species', marker='o', linestyle='-')
            elif 'tor1' in data.coords and 'tor2' in data.coords:
                metric1_selected = data.isel(metric1=1) if 'metric1' in data.coords else data
                metric2_selected = metric1_selected.isel(metric2=1) if 'metric2' in data.coords else metric1_selected
                metric2_selected.plot(ax=axs, x='tor1', y='tor2')
            else:
                data.plot(ax=axs)  
            plt.tight_layout()

        if output_file is not None:
            save_figname = output_file.name
        else:
            save_figname = "fig_{}.png".format(str_data)
            print("Plot saved in {}".format(save_figname))
            fig.savefig(save_figname)
        plt.show()

    if plot_variables:
        print(data_vars)
    
    if plot_coords:
        print(ds_read.coords)
    ds_read.close();