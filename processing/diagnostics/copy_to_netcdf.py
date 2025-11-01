"""
CLI Tool to convert GyselaX HDF5 output files into NetCDF4 files.

Usage :
        python copy_to_netcdf.py <sim_dir>
"""

import argparse
from utils.function_utils import copy_to_netcdf

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert HDF5 files to NetCDF4.")
    parser.add_argument("sim_dir", type=str, help="Directory containing the HDF5 files")
    args = parser.parse_args()

    copy_to_netcdf(args.sim_dir)
