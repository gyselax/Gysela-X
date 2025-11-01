"""
CLI Tool to convert GyselaX NetCDF4 files into a HDF5 restart file.

Usage :
        python copy_to_hdf5.py <gyselax_io_nc> <output_dir>
"""

import argparse
from utils.function_utils import copy_to_hdf5

if __name__ == "__main__":
    """
    Copies the elements from the IO NetCDF4 file (GyselaX_io.nc) to HDF5 files (GyselaX_io.h5, fdistribu_timestepxxxxx.h5)
    """
    parser = argparse.ArgumentParser(description="Copies the NetCDF4 files contents to HDF5 restart files.")
    parser.add_argument("sim_dir", type=str, help="Directory containing the simulation's data / the NetCDF4 files.")
    parser.add_argument("output_dir", type=str, help="Output directory for the HDF5 files")
    args = parser.parse_args()

    copy_to_hdf5(args.sim_dir, output_dir=args.output_dir)
    print("--> Generated restart files.")
