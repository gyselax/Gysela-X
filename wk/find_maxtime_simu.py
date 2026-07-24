#!/usr/bin/env python3
"""
Script to find the file with the maximum time_glob value in HDF5 files.

Usage:
    python find_maxtime_simu.py <file_pattern>
"""

import glob
import sys

import h5py


def find_maxtime_file(file_pattern):
    """
    Find the file with the maximum time_glob value.

    Args:
        file_pattern (str): Glob pattern to match HDF5 files.

    Returns:
        tuple: (max_file, max_time) where max_file is the file with the maximum time_glob,
              and max_time is the corresponding time value. Returns (None, -inf) if no files found.
    """
    max_time = -float("inf")
    max_file = None

    file_list = glob.glob(file_pattern)
    for filename in file_list:
        try:
            with h5py.File(filename, "r") as f:
                if "time_glob" in f:
                    time_glob = f["time_glob"][()]
                    if time_glob > max_time:
                        max_time = time_glob
                        max_file = filename
        except (OSError, KeyError, ValueError) as e:
            print(f"Error reading {filename}: {e}", file=sys.stderr)
    return max_file, max_time


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: find_maxtime_simu.py <file_pattern>", file=sys.stderr)
        sys.exit(1)

    file_pattern = sys.argv[1]
    max_file, max_time = find_maxtime_file(file_pattern)

    if max_file:
        print(f"{max_file} {max_time}")
    else:
        print("No valid files found.", file=sys.stderr)
        sys.exit(1)
