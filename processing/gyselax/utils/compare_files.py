"""
Compare two HDF5 files.
"""

import sys
from argparse import ArgumentParser

import h5py
import numpy as np


def setup_compare_hdf5_parser(parser):
    """
    Setup the parser for the compare_hdf5_files function.
    """
    parser.add_argument("file1", help="Path to the first HDF5 file.")
    parser.add_argument("file2", help="Path to the second HDF5 file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed output.")
    parser.add_argument("--absolute", type=float, help="Absolute tolerance for comparison.")
    parser.add_argument("--relative", type=float, help="Relative tolerance for comparison.")


def compare_hdf5_files(file1_path, file2_path, verbose, absolute_tolerance=None, relative_tolerance=None):
    """
    Compare two HDF5 files.
    """
    # Open the HDF5 files
    with h5py.File(file1_path, "r") as file1, h5py.File(file2_path, "r") as file2:
        # Get the keys (dataset names) from both files
        keys1 = set(file1.keys())
        keys2 = set(file2.keys())

        # Find common keys and keys unique to each file
        common_keys = keys1 & keys2
        unique_keys1 = keys1 - keys2
        unique_keys2 = keys2 - keys1

        # Compare the common datasets
        comparison_results = {}
        all_identical = True
        for key in common_keys:
            data1 = file1[key][()]
            data2 = file2[key][()]

            if absolute_tolerance is not None:
                if np.allclose(data1, data2, atol=absolute_tolerance):
                    comparison_results[key] = "Identical"
                else:
                    comparison_results[key] = "Different"
                    all_identical = False
            elif relative_tolerance is not None:
                if np.allclose(data1, data2, rtol=relative_tolerance):
                    comparison_results[key] = "Identical"
                else:
                    comparison_results[key] = "Different"
                    all_identical = False
            else:
                if np.array_equal(data1, data2):
                    comparison_results[key] = "Identical"
                else:
                    comparison_results[key] = "Different"
                    all_identical = False
        # Display the results if verbose is True
        if verbose:
            print("Common keys:")
            for key, result in comparison_results.items():
                print(f"  {key}: {result}")
                data1 = file1[key][()]
                data2 = file2[key][()]
                if result == "Different":
                    print(f"Data1 for key {key} = {data1}")
                    print(f"Data2 for key {key} = {data2}")
                    print(f"Difference for key {key} = {data1 - data2}")

            print(f"\nKeys unique to {file1_path}:")
            for key in unique_keys1:
                print(f"  {key}")

            print(f"\nKeys unique to {file2_path}:")
            for key in unique_keys2:
                print(f"  {key}")

        # Return 0 if all common variables are the same, otherwise return 1
        return 0 if all_identical else 1


def main(args=None):
    """
    Compare two HDF5 files."
    """

    if args is None:
        parser = ArgumentParser(description="Compare two HDF5 files.")
        setup_compare_hdf5_parser(parser)
        args = parser.parse_args()
    file1_path = args.file1
    file2_path = args.file2
    verbose = args.verbose
    absolute_tolerance = args.absolute
    relative_tolerance = args.relative

    error_code = compare_hdf5_files(file1_path, file2_path, verbose, absolute_tolerance, relative_tolerance)
    sys.exit(error_code)


if __name__ == "__main__":
    main()
