from Field import *
import argparse
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract slice from 5D distribution function")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.h5',
                        type=str,
                        required=False,
                        help='NetCDF or HDF5 file containing the simulation results')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default='species=0,tor1=0,tor2=0',
                        type=str,
                        help="Position of the slice to extract, by default 'species=0,tor1=0,tor2=0' ")
    parser.add_argument('-o','--output',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='output PNG filename for the plot')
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

    print(f"No Cart :{args.no_cart}")

    if args.keys:
        with h5py.File(args.input_file, "r") as f1:
            keys = list(f1.keys())

            print("\nTime independent keys available:")
            for key in keys:
                if key.startswith("timestep"):
                    continue
                obj = f1[key]
                if isinstance(obj, h5py.Dataset):
                    shape = obj.shape
                    if len(shape) == 0:
                        shape_str = "{SCALAR}"
                    else:
                        shape_str = "{" + ", ".join(str(s) for s in shape) + "}"
                    print(f"/{key:<25} Dataset {shape_str}")
                elif isinstance(obj, h5py.Group):
                    print(f"/{key:<25} Group")

        with h5py.File(args.input_file, "r") as f1:
            quantities = list(f1["timestep00000"].keys()) if "timestep00000" in f1 else []

            print("\nTime dependent quantities available:")
            for q in quantities:
                obj = f1["timestep00000"][q]
                if isinstance(obj, h5py.Dataset):
                    shape = obj.shape
                    if len(shape) == 0:
                        shape_str = "{SCALAR}"
                    else:
                        shape_str = "{" + ", ".join(str(s) for s in shape) + "}"
                    print(f"/{q:<25} Dataset {shape_str}")
                elif isinstance(obj, h5py.Group):
                    print(f"/{q:<25} Group")

        sys.exit(0)
    
    field_diag = Field(args.input_file)
    if args.dataset is None:
        field_diag.plot_slice(args.select, figname = args.output, cartesian_coords = args.no_cart)
    else:
        field_diag.plot_slice(args.select, figname = args.output, cartesian_coords = args.no_cart, quantity = args.dataset)
