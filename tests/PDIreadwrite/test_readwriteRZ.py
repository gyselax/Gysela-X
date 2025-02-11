import numpy as np
import os
import sys
import xarray as xr

from argparse import ArgumentParser

# Add processing directory in Python path
current_directory = os.getcwd()
gys_dir = current_directory.split('/tests/')[0]
gys_dir = gys_dir.split('build')[0]
processing_dir = '{}/processing'.format(gys_dir)
print('{} added in path'.format(processing_dir))
sys.path.append(processing_dir)
import utils.math_utils as mut

def compute_example_circular2D_RZ(verbose=True):
    # Definition of the breakpoints for tor1 and tor2       
    min_tor1 = 0.
    max_tor1 = 1.
    nb_bkppoints_tor1 = 16
    min_tor2 = 0.
    max_tor2 = 2*np.pi        
    nb_bkppoints_tor2 = 24
    breakpoints_tor1 = np.linspace(min_tor1, max_tor1, nb_bkppoints_tor1, endpoint=True)
    breakpoints_tor2 = np.linspace(min_tor2, max_tor2, nb_bkppoints_tor2, endpoint=False)

    # Definition of the grid points for tor1 and tor2
    spline_degree = 3
    grid_tor1 = mut.get_greville_points(breakpoints_tor1,'GREVILLE',spline_degree)
    grid_tor2 = mut.get_greville_points(breakpoints_tor2,'PERIODIC',spline_degree)

    # Create R, Z coordinates for a circular cross-section
    R_coord = grid_tor1[:, np.newaxis] * np.sin(grid_tor2)
    Z_coord = grid_tor1[:, np.newaxis] * np.cos(grid_tor2)

    # Create a dataset
    ds_RZ = xr.Dataset(
        {
            "breakpoints_tor1": breakpoints_tor1,
            "breakpoints_tor2": breakpoints_tor2,
            "grid_tor1": grid_tor1,
            "grid_tor2": grid_tor2,
            "R_coord": (("tor1", "tor2"), R_coord),
            "Z_coord": (("tor1", "tor2"), Z_coord),
        },
        coords={
            "tor1": ("tor1", grid_tor1),
            "tor2": ("tor2", grid_tor2),
        }
    )

    if verbose:
        print(ds_RZ)

    return ds_RZ


if __name__ == '__main__':
    parser = ArgumentParser(description="Save an example of (R,Z) coordinates in HDF5 or NETCDF format.")
    parser.add_argument("file", help="Path to the saving file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed output.")

    args = parser.parse_args()

    filesave_path = args.file

    ds_RZ = compute_example_circular2D_RZ(args.verbose)
    ds_RZ.to_netcdf(filesave_path, mode='w', engine='netcdf4')
    print('saving of {}'.format(filesave_path))

    # Load the dataset from the NetCDF file
    # ds_RZ_read = xr.open_dataset(filesave_path)

