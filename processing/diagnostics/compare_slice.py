from Field import *
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compare slices from 5D distribution function")
    parser.add_argument('-i','--input_file_1',
                        action='store',
                        nargs='?',
                        default='input_gyselax.h5',
                        type=str,
                        required=False,
                        help='HDF5 restart file (default: input_gyselax.h5)')
    parser.add_argument('-j','--input_file_2',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        required=False,
                        help='HDF5 restart file (default: input_gyselax.h5)')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default='tor1=10,tor2=4,species=0',
                        type=str,
                        help="Position of the slice to extract, by default 'tor1=10,tor2=4,species=0'")
    parser.add_argument('-o','--output',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='output PNG filename for the plot')

    args = parser.parse_args()
    
    if args.input_file_2 is None:
        Field.compare_slice(args.select, file1 = args.input_file_1, figname=args.output)
    else:
        Field.compare_slice(args.select, file1 = args.input_file_1, file2 = args.input_file_2, figname=args.output)
