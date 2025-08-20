from Field import *
import argparse
import sys
import h5py

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compare slices from 5D distribution function")
    parser.add_argument('-i','--input_file_1',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.h5',
                        type=str,
                        required=False,
                        help='HDF5 restart file (default: GyselaX_io.h5)')
    parser.add_argument('-j','--input_file_2',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        required=False,
                        help='HDF5 restart file (default: GyselaX_io.h5)')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default='tor1=10,tor2=4,species=0',
                        type=str,
                        help="Position of the slice to extract, by default 'tor1=10,tor2=4,species=0'")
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
                        help='output PNG filename for the plot')
    parser.add_argument("--keys",
                        action="store_true",
                        help = 'Shows the keys stored in the hdf5 file.')

    args = parser.parse_args()

    if args.keys:
        with h5py.File(args.input_file_1, "r") as f1:
            keys = list(f1.keys())

            if args.input_file_2 is not None:
                with h5py.File(args.input_file_2, "r") as f2:
                    keys = [k for k in keys if k in f2.keys()]

            print("\nTime independent keys available for comparison :")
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

        with h5py.File(args.input_file_1, "r") as f1:
            quantities = list(f1["timestep00000"].keys()) if "timestep00000" in f1 else []

            if args.input_file_2 is not None:
                with h5py.File(args.input_file_2, "r") as f2:
                    quantities = [q for q in quantities if q in f2["timestep00000"].keys()]

            print("\nTime dependent quantities available for comparison :")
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
