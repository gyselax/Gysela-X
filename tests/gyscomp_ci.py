"""
File: gyscomp_ci.py
Author: K. Obrejan
Contains functions to compare new results with reference ones.
Used in CI.
"""

import os
import sys
from glob import glob

import h5py
import numpy

# ===============================================================================
# === Constants
# ===============================================================================

field_excludes = ["code_version"]


# ===============================================================================
# === Command line parsing
# ===============================================================================

diags_masks = ["f2D/f2D_*.h5"]
simdirs = []
diff_rel_threshold = 1e-12
diff_abs_threshold = 1e-29
display_invalid_count = 5

args = sys.argv[1:]
while len(args) > 0:
    arg = args.pop(0)

    if arg == "-m":
        param = args.pop(0)
        diags_masks = param.split(",")
        continue

    if arg == "-d":
        param = args.pop(0)
        diff_abs_threshold = float(param)
        continue

    if arg == "-p":
        param = args.pop(0)
        diff_rel_threshold = float(param)
        continue

    if arg == "-e":
        param = args.pop(0)
        display_invalid_count = int(param)
        continue

    simdirs.append(arg.rstrip("/"))

if len(simdirs) != 2:
    print("Parameter error: 2 directories must be specified")
    sys.exit(2)

if len(diags_masks) == 0:
    print("Parameter error: specify at least one diagnostics")
    sys.exit(2)


# ===============================================================================
# === Functions
# ===============================================================================


def text_red(s):
    """Adds the ANSI color escape codes for red"""
    return f"\033[0;31m{s}\033[0;m"


def text_green(s):
    """Adds the ANSI color escape codes for green"""
    return f"\033[0;32m{s}\033[0;m"


def text_purple(s):
    """Adds the ANSI color escape codes for purple"""
    return f"\033[0;35m{s}\033[0;m"


# ===============================================================================
# === Main code
# ===============================================================================

print(f"Comparison between {simdirs[0]} [1] and {simdirs[1]} [2]")
print(f"  * Mask for diag names: {', '.join(diags_masks)}")
print(f"  * Threshold on relative differences: {diff_rel_threshold:.1e}")
print(f"  * Threshold on absolute differences: {diff_abs_threshold:.1e}")
print(f"  * Fields to be excluded: {', '.join(field_excludes)} (shown in {text_purple('purple')})")
print()

# Prepending masks with "sp*/" if necessary

# Listing diag files that will be processed
diag_files = []
for diags_mask in diags_masks:
    file_list = sorted(glob(f"{simdirs[0]}/{diags_mask}"))
    if len(file_list) == 0:
        file_list = sorted(glob(f"{simdirs[0]}/sp*/{diags_mask}"))
    diag_files.extend([s[len(simdirs[0]) + 1 :] for s in file_list])

if len(diag_files) == 0:
    print("Error: No diagnostics files found in [1]")
    sys.exit(2)

# Main loop on all diag files
passed = True
largest_diff_float = 1e-100
for diag_file in diag_files:
    # Load target diag file in both directory
    f5_dir1 = h5py.File(os.path.join(simdirs[0], diag_file))
    f5_dir2 = h5py.File(os.path.join(simdirs[1], diag_file))

    # Display the time (if available)
    if "time_diag" in f5_dir1:
        time_diag = f5_dir1["time_diag"][0]
        print(f"---> File {diag_file} (at time = {time_diag})")
    else:
        print(f"---> File {diag_file}")

    for field in f5_dir1:
        data1 = numpy.atleast_1d(f5_dir1[field][()])
        data2 = numpy.atleast_1d(f5_dir2[field][()])

        # Check if the field is integer or float
        is_integer = data1.dtype.name.startswith("int")
        info = f"  [{'i' if is_integer else 'f'}] {field:25} -- "

        # Disjunction for each type
        if is_integer:
            # For integers: absolute difference compared to a threshold of 0.5
            diff = abs(data2 - data1)
            threshold = 0.5
            diff_type = "absolute"
        else:
            # For floats: 1- compute relative difference
            #             2- filter out absolute errors below `diff_abs_threshold`
            #             3- compare to `diff_rel_threshold`
            data1[data1 == 0.0] = 1e-100
            diff = abs(data1 - data2) / data1
            diff[abs(data1 - data2) < diff_abs_threshold] = 0.0
            threshold = diff_rel_threshold
            diff_type = "relative"

        # Sorting differences from largest to smallest
        invalid_idx = sorted(zip(*(diff > threshold).nonzero()), key=lambda idx, diff_=diff: -diff_[idx])

        # Display result
        if len(invalid_idx) == 0:
            if field in field_excludes:
                info += text_purple("No differences")
            else:
                info += text_green("No differences")
                if not is_integer:
                    largest_diff_float = max(largest_diff_float, diff.max())
            print(info)
        else:
            if field in field_excludes:
                info += text_purple(f"{len(invalid_idx)} differences")
            else:
                info += text_red(f"{len(invalid_idx)} differences")
                passed = False
                if not is_integer:
                    largest_diff_float = max(largest_diff_float, diff[invalid_idx[0]])

            info += f" (top {display_invalid_count} {diff_type} differences shown below)"
            print(info)

            # Displaying top differences
            for idx in invalid_idx[:display_invalid_count]:
                print(f"          {idx!s:15} {data1[idx]:15.5g}   vs {data2[idx]:15.5g}   -> {diff[idx]:10.1e}")

    print()


print(f"Largest relative error on floats: {largest_diff_float}")
info = "Result: "
if passed:
    info += text_green("test passed")
    print(info)
    sys.exit(0)
else:
    info += text_red("test failed")
    print(info)
    sys.exit(1)
