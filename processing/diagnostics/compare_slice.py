"""
CLI Tool to compare slices from the simulation data.

Usage :
        python extract_slice.py -i <input_file_1> -j <input_file_2>  -s <select> -d <dataset> -o <output>
"""
import argparse
import sys
from itertools import chain
from Field import *
from netCDF4 import Dataset # pylint: disable=no-name-in-module,import-error

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compare slices from 5D distribution function")
    parser.add_argument('-i','--input_file_1',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.nc',
                        type=str,
                        required=False,
                        help='NetCDF4 IO file (default: GyselaX_io.nc)')
    parser.add_argument('-j','--input_file_2',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.nc',
                        type=str,
                        required=False,
                        help='NetCDF4 IO file (default: GyselaX_io.nc)')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default='',
                        type=str,
                        required=False,
                        help="Position of the slice to extract (default: '')")
    parser.add_argument('-d','--dataset',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='Name of the dataset to plot')
    parser.add_argument('-o','--output',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='output PNG/MP4 filename for the plot')
    parser.add_argument("--keys",
                        action="store_true",
                        help = 'Shows the keys stored in the hdf5 file.')

    args = parser.parse_args()

    if args.keys:
        with Dataset(args.input_file_1, "r") as ds1:
            keys = list(chain(ds1.variables.keys(),ds1.groups.keys()))

            if args.input_file_2 is not None:
                with Dataset(args.input_file_2, "r") as ds2:
                    keys2 = list(chain(ds2.variables.keys(),ds2.groups.keys()))
                    keys = [k for k in keys if k in keys2]

            print("\nTime independent keys available:")
            for key in keys:
                if key.startswith("timestep"):
                    continue

                if key in ds1.variables:
                    var = ds1.variables[key]
                    dims = var.dimensions
                    dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                    print(f"/{key:<35} Variable {dims_str}")

                elif key in ds1.groups:
                    print(f"/{key:<35} Group")

        with Dataset(args.input_file_1, "r") as ds1:
            if "timestep00000" in ds1.groups:
                quantities = list(chain(ds1.groups["timestep00000"].variables.keys(),
                           ds1.groups["timestep00000"].groups.keys()))
            else:
                quantities = []

            if args.input_file_2 is not None:
                with Dataset(args.input_file_2, "r") as ds2:
                    if "timestep00000" in ds2.groups:
                        quantities2 = list(chain(ds2.groups["timestep00000"].variables.keys(),
                                      ds2.groups["timestep00000"].groups.keys()))
                        quantities = [q for q in quantities if q in quantities2]
                    else:
                        quantities = []

            print("\nTime dependent quantities available:")
            for q in quantities:
                if q in ds1.groups["timestep00000"].variables:
                    var = ds1.groups["timestep00000"].variables[q]
                    dims = var.dimensions
                    dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                    print(f"/{q:<35} Variable {dims_str}")

                elif q in ds1.groups["timestep00000"].groups:
                    print(f"/{q:<35} Group")

        sys.exit(0)

    if args.input_file_2 is None:
        if args.dataset is None:
            Field.compare_slice(args.select, file1=args.input_file_1, figname=args.output)
        else:
            Field.compare_slice(args.select, file1=args.input_file_1, quantity=args.dataset, figname=args.output)
    else:
        if args.dataset is None:
            Field.compare_slice(args.select, file1=args.input_file_1, file2=args.input_file_2, figname=args.output)
        else:
            Field.compare_slice(args.select, file1=args.input_file_1, file2=args.input_file_2, quantity=args.dataset, figname=args.output)
