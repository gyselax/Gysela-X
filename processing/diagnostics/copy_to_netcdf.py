"""
CLI Tool to convert GyselaX HDF5 output files into a NetCDF4 file.

Usage :
        python copy_to_netcdf.py <input_dir> <gyselax_io_h5> <output_file>
"""

import argparse
from utils.function_utils import copy_to_netcdf

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Group fdistribu datasets by timestep")
    parser.add_argument("input_dir", type=str, help="Directory containing the fdistribu*.h5 files")
    parser.add_argument(
        "gyselax_io_h5", type=str, help="Default GyselaX_io.h5, file containing the simulation's results"
    )
    parser.add_argument("output_file", type=str, help="Folder and name of the output file")
    args = parser.parse_args()

    copy_to_netcdf(args.input_dir, args.gyselax_io_h5, args.output_file)
    print(f"--> Generated {args.output_file}")
