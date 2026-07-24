"""
CLI Tool to convert GyselaX HDF5 output files into NetCDF4 files.

Usage :
        python copy_to_netcdf.py <sim_dir>
"""

import argparse

from gyselax.utils.function_utils import copy_to_netcdf


def setup_copy_to_netcdf_parser(parser):
    parser.add_argument("sim_dir", type=str, help="Directory containing the HDF5 files")


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="Convert HDF5 files to NetCDF4.")
        setup_copy_to_netcdf_parser(parser)
        args = parser.parse_args()
    copy_to_netcdf(args.sim_dir)


if __name__ == "__main__":
    main()
