"""
CLI Tool to convert GyselaX NetCDF4 files into a HDF5 restart file.

Usage :
        python copy_to_hdf5.py <gyselax_io_nc> <output_dir>
"""

import argparse

from gyselax.utils.function_utils import copy_to_hdf5


def setup_copy_to_hdf5_parser(parser):
    parser.add_argument("sim_dir", type=str, help="Directory containing the simulation's data / the NetCDF4 files.")
    parser.add_argument("output_dir", type=str, help="Output directory for the HDF5 files")


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="Convert NetCDF4 files to HDF5.")
        setup_copy_to_hdf5_parser(parser)
        args = parser.parse_args()

    copy_to_hdf5(args.sim_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
