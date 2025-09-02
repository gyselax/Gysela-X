"""
CLI Tool to extract a slice from the simulation data.

Usage :
        python extract_slice.py -i <input_file>  -s <select> -o <output> -d <dataset>
"""
from Field import Field # pylint: disable=import-error
from netCDF4 import Dataset # pylint: disable=no-name-in-module
import argparse
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract slice from 5D distribution function")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.nc',
                        type=str,
                        required=False,
                        help='NetCDF4 IO file (default:GyselaX_io.nc)')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default='',
                        type=str,
                        help="Position of the slice to extract (default: '')")
    parser.add_argument('-o','--output',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        required=False,
                        help='output PNG/MP4 filename for the plot')
    parser.add_argument('-d','--dataset',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='Name of the dataset to plot')
    parser.add_argument("--keys",
                        action="store_true",
                        help = 'Shows the keys stored in the hdf5 file')
    parser.add_argument("--no_cart",
                        action="store_false",
                        help = "Whether the generated slice should be in cartesian coordinates")


    args = parser.parse_args()

    if args.keys:
        with Dataset(args.input_file, "r") as ds:
            print("\nTime independent keys available:")
            for key, var in ds.variables.items():
                if key.startswith("timestep"):
                    continue
                dims = var.dimensions
                dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                print(f"/{key:<35} Variable {dims_str}")

            print("\nTime dependent quantities available:")
            if "timestep00000" in ds.groups:
                group = ds.groups["timestep00000"]
                for q, var in group.variables.items():
                    dims = var.dimensions
                    dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                    print(f"/{q:<35} Variable {dims_str}")
            else:
                print("None")
        sys.exit(0)
    
    if args.dataset is None:
        print("Choose a dataset contained in the NetCDF4 file. To list available quantities, use '--keys'")
        sys.exit(0)

    field_diag = Field(args.input_file)
    field_diag.plot_slice(args.dataset, str_select=args.select, figname = args.output, cartesian_coords = args.no_cart)
