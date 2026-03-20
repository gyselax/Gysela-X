#!/usr/bin/env python3
import glob
import h5py
import sys


def find_maxtime_file(file_pattern):
    max_time = -float("inf")
    max_file = None

    file_list = glob.glob(file_pattern)
    for file in file_list:
        try:
            with h5py.File(file, "r") as f:
                if "time_glob" in f:
                    time_glob = f["time_glob"][()]
                    if time_glob > max_time:
                        max_time = time_glob
                        max_file = file
        except Exception as e:
            print(f"Error reading {file}: {e}", file=sys.stderr)
    return max_file, max_time


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: find_maxtime_file.py <file_pattern>", file=sys.stderr)
        sys.exit(1)

    file_pattern = sys.argv[1]
    max_file, max_time = find_maxtime_file(file_pattern)

    if max_file:
        print(f"{max_file} {max_time}")  # Only print the filename
    else:
        print("No valid files found.", file=sys.stderr)
        sys.exit(1)
