"""
Compare two HDF5 (or NetCDF4) files.

Exit code: 0 if every common dataset matches, 1 otherwise.

Tolerance rule (when --absolute and/or --relative is given):
    |a - b| <= atol + rtol * |b|
A tolerance that is not given is 0 (NumPy would otherwise silently use
rtol=1e-5, which is what made `--absolute=1e-20` still behave as a relative
comparison).
"""

import sys
from argparse import ArgumentParser

import h5py
import numpy as np

MAX_DIFFS_SHOWN = 5


def text_red(s):
    """Adds the ANSI color escape codes for red"""
    return f"\033[0;31m{s}\033[0;m"


def text_green(s):
    """Adds the ANSI color escape codes for green"""
    return f"\033[0;32m{s}\033[0;m"


def text_purple(s):
    """Adds the ANSI color escape codes for purple"""
    return f"\033[0;35m{s}\033[0;m"


def setup_compare_hdf5_parser(parser):
    """
    Setup the parser for the compare_hdf5_files function.
    """
    parser.add_argument("file1", help="Path to the first HDF5 file.")
    parser.add_argument("file2", help="Path to the second HDF5 file.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed output.")
    parser.add_argument("--absolute", type=float, help="Absolute tolerance for comparison (default 0).")
    parser.add_argument("--relative", type=float, help="Relative tolerance for comparison (default 0).")
    parser.add_argument("--equal-nan", action="store_true", help="Treat NaNs at the same position as equal.")
    parser.add_argument(
        "--exclude", type=str, help="Comma-separated list of variable names to exclude from comparison."
    )
    parser.add_argument(
        "--var", type=str, help="Comma-separated list of variable names to include in comparison (all others excluded)."
    )


def collect_datasets(h5file):
    """
    Return {path: dataset} for every dataset in the file, including those in sub-groups.
    """
    datasets = {}

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    h5file.visititems(visitor)
    return datasets


def is_numeric(arr):
    """
    Check if an array is numeric.
    """
    return np.issubdtype(arr.dtype, np.number)


def difference_mask(data1, data2, atol, rtol, equal_nan):
    """
    Boolean array (mask_diffvalues), True where the two arrays differ (shapes must be equal).
    """
    if atol is None and rtol is None:
        # Exact comparison
        if is_numeric(data1) and is_numeric(data2) and equal_nan:
            both_nan = np.isnan(data1) & np.isnan(data2)
            return (data1 != data2) & ~both_nan
        return data1 != data2

    if not (is_numeric(data1) and is_numeric(data2)):
        return data1 != data2

    # Check if both arrays are integers
    is_integer = np.issubdtype(data1.dtype, np.integer) and np.issubdtype(data2.dtype, np.integer)

    if is_integer:
        # For integers: use absolute difference with threshold of 0.5
        # Since integers can only differ by whole numbers, any difference >= 0.5 means they're different
        atol = 0.5 if atol is None else max(atol, 0.5)
        return np.abs(data1 - data2) >= atol

    atol = 0.0 if atol is None else atol
    rtol = 0.0 if rtol is None else rtol
    return ~np.isclose(data1, data2, atol=atol, rtol=rtol, equal_nan=equal_nan)


def compare_datasets(data1, data2, atol, rtol, equal_nan):
    """
    Return (same_shape, is_identical, mask_diffvalues_or_None).
    """
    same_shape = data1.shape == data2.shape
    if not same_shape:
        return False, False, None
    mask_diffvalues = np.asarray(difference_mask(data1, data2, atol, rtol, equal_nan))
    is_identical = not mask_diffvalues.any()
    return True, is_identical, mask_diffvalues


def print_error_metrics(data1, data2, status):
    """Print max absolute and relative error metrics for numeric data."""
    if not (is_numeric(data1) and is_numeric(data2)):
        return

    d1 = data1.astype(np.float64)
    d2 = data2.astype(np.float64)
    abs_err = np.abs(d1 - d2)

    # Check if both arrays are integers
    is_integer = np.issubdtype(data1.dtype, np.integer) and np.issubdtype(data2.dtype, np.integer)

    if not is_integer:
        # Floats: always print error metrics
        scale = np.maximum(np.abs(d1), np.abs(d2))
        rel_err = np.divide(abs_err, scale, out=np.zeros_like(abs_err), where=scale > 0)
        print(f"    max absolute difference = {np.max(abs_err):.17e}")
        print(f"    max relative difference = {np.max(rel_err):.17e}")
    else:
        # Integers: only print error metrics if not identical
        if status != "Identical":
            print(f"    max absolute difference = {np.max(abs_err):.17e}")


def report_difference(key, data1, data2, mask_diffvalues, status, atol=None, rtol=None):
    """
    Print a report of the differences between two datasets.

    Args:
        key: Variable name
        data1, data2: Arrays to compare
        mask_diffvalues: Boolean array where True indicates differing values
        status: "Identical", "Different", or "Excluded"
        atol: Absolute tolerance
        rtol: Relative tolerance
    """
    # Deduce color from status
    if status == "Excluded":
        color_func = text_purple
    elif status == "Identical":
        color_func = text_green
    else:  # "Different"
        color_func = text_red

    # Format tolerance info
    atol_str = f"{atol:.0e}" if atol is not None else "None"
    rtol_str = f"{rtol:.0e}" if rtol is not None else "None"
    tol_info = f" (relative: {rtol_str}, absolute: {atol_str})"

    # mask_diffvalues is now NEVER None (shape mismatches handled before calling)
    n_diff = int(mask_diffvalues.sum())
    print(f"    {color_func(status)} - {n_diff} of {mask_diffvalues.size} element(s) differ{tol_info}")

    # Then print error metrics
    print_error_metrics(data1, data2, status)

    # Only print individual differences for non-identical arrays
    if status != "Identical":
        # Get all differing indices
        diff_indices = np.argwhere(mask_diffvalues)

        # Sort by absolute difference (descending)
        if is_numeric(data1) and is_numeric(data2):
            d1 = data1.astype(np.float64)
            d2 = data2.astype(np.float64)
            abs_err_all = np.abs(d1 - d2)
            error_values = abs_err_all[mask_diffvalues]

            # Get indices of top MAX_DIFFS_SHOWN within the mask
            top_local_indices = np.argsort(-error_values)[:MAX_DIFFS_SHOWN]
            top_indices = diff_indices[top_local_indices]
        else:
            # For non-numeric, just take first MAX_DIFFS_SHOWN
            top_indices = diff_indices[:MAX_DIFFS_SHOWN]

        # Print header
        print("    Top differences:")

        # Print top MAX_DIFFS_SHOWN
        for i in top_indices:
            i = tuple(int(k) for k in i)
            v1 = data1[i] if i else data1
            v2 = data2[i] if i else data2
            if is_numeric(data1) and is_numeric(data2):
                diff = abs(float(v1) - float(v2))

                # Check if both arrays are integers
                is_integer = np.issubdtype(data1.dtype, np.integer) and np.issubdtype(data2.dtype, np.integer)

                if not is_integer:
                    scale = max(abs(float(v1)), abs(float(v2)))
                    rel = diff / scale if scale > 0 else 0.0
                    print(f"    index {i}: {v1!r} vs {v2!r}  (|diff| = {diff:.17e}, relative = {rel:.3e})")
                else:
                    print(f"    index {i}: {v1!r} vs {v2!r}  (|diff| = {diff:.17e})")
            else:
                print(f"    index {i}: {v1!r} vs {v2!r}")

        if len(diff_indices) > MAX_DIFFS_SHOWN:
            print(f"    ... and {len(diff_indices) - MAX_DIFFS_SHOWN} more")


def compare_hdf5_files(
    file1_path,
    file2_path,
    verbose,
    absolute_tolerance=None,
    relative_tolerance=None,
    equal_nan=False,
    exclude_vars=None,
    var_vars=None,
):
    """
    Compare two HDF5 files. Returns 0 if all common datasets match, 1 otherwise.
    """
    exclude_list = []
    if exclude_vars:
        exclude_list = [v.strip() for v in exclude_vars.split(",") if v.strip()]

    var_list = []
    if var_vars:
        var_list = [v.strip() for v in var_vars.split(",") if v.strip()]

    if var_list and exclude_list:
        print("Error: --var and --exclude are mutually exclusive. Please use only one.")
        return 1

    with h5py.File(file1_path, "r") as file1, h5py.File(file2_path, "r") as file2:
        datasets1 = collect_datasets(file1)
        datasets2 = collect_datasets(file2)

        keys1 = set(datasets1)
        keys2 = set(datasets2)
        common_keys = sorted(keys1 & keys2)
        unique_keys1 = sorted(keys1 - keys2)
        unique_keys2 = sorted(keys2 - keys1)

        if var_list:
            missing_vars = [v for v in var_list if v not in common_keys]
            if missing_vars:
                print(f"Error: The following variables in --var do not exist in both files: {', '.join(missing_vars)}")
                return 1
            common_keys = [k for k in common_keys if k in var_list]
        elif exclude_list:
            common_keys = [k for k in common_keys if k not in exclude_list]

        all_identical = True
        results = []  # (key, same_shape, is_identical, data1, data2, mask_diffvalues)
        for key in common_keys:
            data1 = datasets1[key][()]
            data2 = datasets2[key][()]
            data1 = np.asarray(data1)
            data2 = np.asarray(data2)
            same_shape, is_identical, mask_diffvalues = compare_datasets(
                data1, data2, absolute_tolerance, relative_tolerance, equal_nan
            )
            if not same_shape or not is_identical:
                all_identical = False
            results.append((key, same_shape, is_identical, data1, data2, mask_diffvalues))

        if verbose:
            if var_list:
                print(f"Included variables: {', '.join(var_list)}")
            elif exclude_list:
                print(f"Excluded variables: {', '.join(exclude_list)}")
            print("Common keys:")
            for key, same_shape, is_identical, data1, data2, mask_diffvalues in results:
                print(f"  {key}:")
                # Handle shape mismatch separately
                if not same_shape:
                    # For shape mismatch, just print the shapes
                    print(f"    Different - shape mismatch: {data1.shape} vs {data2.shape}")
                else:
                    # Normal comparison
                    status = "Identical" if is_identical else "Different"
                    report_difference(
                        key, data1, data2, mask_diffvalues, status, atol=absolute_tolerance, rtol=relative_tolerance
                    )

            # Print error metrics for excluded float variables in purple (only when using --exclude)
            if exclude_list:
                print("\nExcluded variables error metrics:")
                for excl_var in exclude_list:
                    if excl_var in datasets1 and excl_var in datasets2:
                        excl_data1 = datasets1[excl_var][()]
                        excl_data2 = datasets2[excl_var][()]
                        excl_data1 = np.asarray(excl_data1)
                        excl_data2 = np.asarray(excl_data2)

                        # Only process floats
                        if is_numeric(excl_data1) and is_numeric(excl_data2):
                            is_integer = np.issubdtype(excl_data1.dtype, np.integer) and np.issubdtype(
                                excl_data2.dtype, np.integer
                            )
                            if not is_integer:  # Only floats
                                print(f"  {excl_var}:")
                                excl_mask_diffvalues = np.asarray(
                                    difference_mask(
                                        excl_data1, excl_data2, absolute_tolerance, relative_tolerance, equal_nan
                                    )
                                )
                                report_difference(
                                    excl_var,
                                    excl_data1,
                                    excl_data2,
                                    excl_mask_diffvalues,
                                    "Excluded",
                                    atol=absolute_tolerance,
                                    rtol=relative_tolerance,
                                )

            print(f"\nKeys unique to {file1_path}:")
            for key in unique_keys1:
                print(f"  {key}")

            print(f"\nKeys unique to {file2_path}:")
            for key in unique_keys2:
                print(f"  {key}")

        return 0 if all_identical else 1


def main(args=None):
    """
    Compare two HDF5 files.
    """
    if args is None:
        parser = ArgumentParser(description="Compare two HDF5 files.")
        setup_compare_hdf5_parser(parser)
        args = parser.parse_args()

    error_code = compare_hdf5_files(
        args.file1,
        args.file2,
        args.verbose,
        args.absolute,
        args.relative,
        args.equal_nan,
        args.exclude,
        args.var,
    )
    sys.exit(error_code)


if __name__ == "__main__":
    main()
