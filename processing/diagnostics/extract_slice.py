from Field import *
import argparse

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

    args = parser.parse_args()
    field_diag = Field(args.input_file)
    if args.dataset is None:
        field_diag.plot_slice_str(args.select, figname = args.output, cartesian_coords = False)
    else:
        field_diag.plot_slice_str(args.select, figname = args.output, cartesian_coords = False, quantity = args.dataset)
