"""
Compare two HDF5 (or NetCDF4) files.

Exit code: 0 if every common dataset matches, 1 otherwise.

Tolerance rule (when --absolute and/or --relative is given):
    |a - b| <= atol + rtol * |b|
A tolerance that is not given is 0 (NumPy would otherwise silently use
rtol=1e-5, which is what made `--absolute=1e-20` still behave as a relative
comparison).
"""

import glob
import itertools
import math
import os
import sys
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import netCDF4
import numpy as np

from gyselax.initialisation.init_distribution_function import MPI_DISTRIBUTED_DIMS, mpi_local_slices

# Target size of the tiles in which the distribution functions are compared
TILE_BYTES = 512 * 1024**2

# Relative tolerance below which coordinates are considered equal up to rounding
COORD_RTOL = 1e-12

# Maximum number of differences shown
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
                print(
                    f"Warning: The following variables in --var do not exist in both files and will be skipped: {', '.join(missing_vars)}"
                )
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


def setup_compare_fdistribu_parser(parser):
    """
    Setup the parser for the compare_fdistribu_files function.
    """
    parser.add_argument(
        "first",
        help="Distribution function in a single file (e.g. GyselaX_fdistribu_d00000.nc) or prefix of the "
        "files per MPI process (e.g. <folder>/fdistribu/GyselaX_fdistribu_d00000 for "
        "<folder>/fdistribu/GyselaX_fdistribu_d00000_r<rank>.nc)"
        ". A prefix also matches the single file <prefix>.nc.",
    )
    parser.add_argument(
        "second", help="Same as first. Both can come from runs with different numbers of MPI processes."
    )
    parser.add_argument("-j", "--jobs", type=int, default=8, help="Number of processes reading the files (default: 8)")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Print the progress and the comparison of every file."
    )
    parser.add_argument("--absolute", type=float, help="Absolute tolerance for comparison.")
    parser.add_argument("--relative", type=float, help="Relative tolerance for comparison.")


def _compare_arrays(reference, data, absolute_tolerance=None, relative_tolerance=None):
    """Number of elements out of tolerance, maximum absolute and relative differences."""
    reference = np.asarray(reference, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    if np.array_equal(reference, data, equal_nan=True):
        return 0, 0.0, 0.0
    diff = np.abs(data - reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(reference != 0.0, diff / np.abs(reference), np.where(diff == 0.0, 0.0, np.inf))
    nan_mismatch = np.isnan(reference) != np.isnan(data)
    diff = np.where(np.isnan(reference) & np.isnan(data), 0.0, diff)
    rel = np.where(np.isnan(reference) & np.isnan(data), 0.0, rel)
    if absolute_tolerance is not None:
        bad = diff > absolute_tolerance
    elif relative_tolerance is not None:
        bad = rel > relative_tolerance
    else:
        bad = diff != 0.0
    bad |= nan_mismatch
    return int(np.count_nonzero(bad)), float(np.nanmax(diff, initial=0.0)), float(np.nanmax(rel, initial=0.0))


def _compare_variable(name, first, second):
    """
    Compare a coordinate or scalar variable of two distribution function files.

    Floating point values differing by less than COORD_RTOL relative to their magnitude
    are considered rounding differences.

    Returns:
        str or None: None when identical, a message starting with WARNING for rounding
        differences, an error message otherwise
    """
    if first.shape != second.shape:
        return f"variable {name}: shapes {first.shape} and {second.shape} differ"
    if np.array_equal(first, second):
        return None
    if np.issubdtype(first.dtype, np.floating) and np.issubdtype(second.dtype, np.floating):
        max_abs = float(np.max(np.abs(first - second)))
        scale = max(1.0, float(np.max(np.abs(first))))
        if max_abs <= COORD_RTOL * scale:
            return f"WARNING: variable {name} differs by rounding only (max abs diff {max_abs:.3e})"
        return f"variable {name} differs (max abs diff {max_abs:.3e})"
    return f"variable {name} differs: {first} and {second}"


def _open_layout(path):
    """
    Files of a distribution function saved in a single file or as one file per MPI process.

    Returns:
        dict: 'label', 'files', 'per_rank', 'dims', 'shape' (global shape, None when it is not
        stored in the files) and 'chunking' of fdistribu
    """
    if not os.path.isfile(path) and os.path.isfile(f"{path}.nc"):
        path = f"{path}.nc"
    if os.path.isfile(path):
        with netCDF4.Dataset(path) as nc:
            var = nc["fdistribu"]
            return {
                "label": path,
                "files": [path],
                "per_rank": False,
                "dims": var.dimensions,
                "shape": var.shape,
                "chunking": var.chunking(),
            }

    files = sorted(glob.glob(f"{path}_r[0-9][0-9][0-9][0-9][0-9].nc"))
    if not files:
        if path.endswith((".nc", ".h5")):
            raise ValueError(f"{path}: no such file")
        raise ValueError(f"{path} is neither a file nor the prefix of {path}_r<rank>.nc files")
    ranks = [int(f[-8:-3]) for f in files]
    missing = sorted(set(range(max(ranks) + 1)) - set(ranks))
    if missing:
        raise ValueError(
            f"{len(missing)} of the {max(ranks) + 1} files {path}_r<rank>.nc are missing, ranks {missing[:20]}"
        )
    with netCDF4.Dataset(files[0]) as nc:
        dims = nc["fdistribu"].dimensions
        chunking = nc["fdistribu"].chunking()
        shape = (
            tuple(int(n) for n in nc.fdistribu_global_extents) if "fdistribu_global_extents" in nc.ncattrs() else None
        )
    return {
        "label": f"{len(files)} x {path}_r<rank>.nc",
        "files": files,
        "per_rank": True,
        "dims": dims,
        "shape": shape,
        "chunking": chunking,
    }


def _initconfig_shape(prefix, dims):
    """
    Global shape of fdistribu from the GyselaX_initconfig.nc next to the files or in their parent folder
    (result directory of a simulation saving them in fdistribu/), None if absent.
    """
    folder = os.path.dirname(prefix)
    candidates = [os.path.join(f, "GyselaX_initconfig.nc") for f in (folder, os.path.join(folder, os.pardir))]
    path = next((p for p in candidates if os.path.isfile(p)), None)
    if path is None:
        return None
    with netCDF4.Dataset(path) as nc:
        if not all(d in nc.dimensions for d in dims):
            return None
        return tuple(nc.dimensions[d].size for d in dims)


def _set_blocks(layout):
    """
    Add to the layout the global block held by every file, deduced from the MPI decomposition of the
    simulation along the dimensions that are split in the files, and the coordinates and scalars of
    the distribution function.

    Returns:
        list[str]: Errors on the layout of the files
    """
    dims, shape = layout["dims"], layout["shape"]
    if not layout["per_rank"]:
        layout["blocks"] = [[slice(0, n) for n in shape]]
        with netCDF4.Dataset(layout["files"][0]) as nc:
            layout["variables"] = {name: np.asarray(v[...]) for name, v in nc.variables.items() if name != "fdistribu"}
        return []

    sizes = dict(zip(dims, shape))
    nfiles = len(layout["files"])
    # Every file holds a block of the same shape: the split dimensions are those smaller than the global ones
    with netCDF4.Dataset(layout["files"][0]) as nc:
        local_shape = nc["fdistribu"].shape
    split_dims = [d for d, n, n_local in zip(dims, shape, local_shape) if n_local < n]
    rank_slices = [mpi_local_slices(sizes, split_dims, nfiles, r) for r in range(nfiles)]
    layout["blocks"] = [[sl.get(d, slice(0, n)) for d, n in zip(dims, shape)] for sl in rank_slices]
    errors = []
    variables = {}
    for path, block, slices in zip(layout["files"], layout["blocks"], rank_slices):
        block_shape = tuple(b.stop - b.start for b in block)
        with netCDF4.Dataset(path) as nc:
            var = nc["fdistribu"]
            if var.dimensions != dims or var.shape != block_shape:
                errors.append(f"{path}: fdistribu {var.dimensions} {var.shape}, expected {dims} {block_shape}")
                continue
            if "fdistribu_local_starts" in nc.ncattrs():
                starts = [int(i) for i in nc.fdistribu_local_starts]
                if starts != [b.start for b in block]:
                    errors.append(f"{path}: fdistribu_local_starts {starts}, expected {[b.start for b in block]}")
            for name, v in nc.variables.items():
                if name == "fdistribu":
                    continue
                values = np.asarray(v[...])
                if name in slices:
                    full = variables.setdefault(name, np.zeros(sizes[name], dtype=values.dtype))
                    full[slices[name]] = values
                elif name not in variables:
                    variables[name] = values
                elif not np.array_equal(variables[name], values):
                    errors.append(f"{path}: variable {name} differs from the other files")
    layout["variables"] = variables
    return errors


def _tile_shape(layouts):
    """
    Shape of the tiles in which both distribution functions are read.

    The tiles span the whole species, vpar and mu dimensions, so that a tile of a contiguous file is
    made of a few long runs, and the chunk size of the chunked files along the other toroidal
    dimensions, so that whole chunks are read. The tor1 extent is then reduced to bound the tile size.
    """
    dims, shape = layouts[0]["dims"], layouts[0]["shape"]
    chunkings = [layout["chunking"] for layout in layouts if layout["chunking"] != "contiguous"]
    tile = list(shape)
    for axis, dim in enumerate(dims):
        if dim in MPI_DISTRIBUTED_DIMS and chunkings:
            tile[axis] = min(chunking[axis] for chunking in chunkings)
    for dim in (*MPI_DISTRIBUTED_DIMS, "vpar"):
        if dim not in dims:
            continue
        axis = dims.index(dim)
        while tile[axis] > 1 and math.prod(tile) * 8 > TILE_BYTES:
            tile[axis] = (tile[axis] + 1) // 2
    return tile


def _intersect(block_a, block_b):
    """Intersection of two blocks (lists of slices), None when empty."""
    inter = [slice(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(block_a, block_b)]
    return None if any(s.start >= s.stop for s in inter) else inter


def _compare_tiles(first, second, tiles, absolute_tolerance, relative_tolerance):
    """
    Compare both distribution functions on a list of tiles. On each tile, the part of every file
    overlapping the tile is read once, then the overlapping parts of the two sides are compared.

    Returns:
        dict: {(first file index, second file index): (out of tolerance, max abs diff, max rel diff)}
    """
    stats = {}
    handles = {}

    def _open(side, index):
        key = (side, index)
        if key not in handles:
            if len(handles) >= 64:
                handles.pop(next(iter(handles))).close()
            handles[key] = netCDF4.Dataset((first, second)[side]["files"][index])
            handles[key].set_auto_mask(False)
        return handles[key]["fdistribu"]

    def _local(sel, block):
        return tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip(sel, block))

    try:
        for tile in tiles:
            pieces = []
            for side, layout in enumerate((first, second)):
                pieces.append([])
                for index, block in enumerate(layout["blocks"]):
                    inter = _intersect(tile, block)
                    if inter is not None:
                        pieces[side].append((index, inter, _open(side, index)[_local(inter, block)]))
            for index_a, inter_a, data_a in pieces[0]:
                for index_b, inter_b, data_b in pieces[1]:
                    overlap = _intersect(inter_a, inter_b)
                    if overlap is None:
                        continue
                    result = _compare_arrays(
                        data_a[_local(overlap, inter_a)],
                        data_b[_local(overlap, inter_b)],
                        absolute_tolerance,
                        relative_tolerance,
                    )
                    prev = stats.get((index_a, index_b), (0, 0.0, 0.0))
                    stats[(index_a, index_b)] = (prev[0] + result[0], max(prev[1], result[1]), max(prev[2], result[2]))
    finally:
        for nc in handles.values():
            nc.close()
    return stats


def compare_fdistribu_files(
    first_path, second_path, verbose=False, absolute_tolerance=None, relative_tolerance=None, jobs=1
):
    """
    Compare two distribution functions, each saved in a single file or as one file per MPI process.

    The block held by each per-process file is deduced from the number of files and the dimensions
    split in them with the MPI decomposition of the simulation, and checked against the
    fdistribu_local_starts attribute when present. Both distribution functions are read tile by tile.

    Returns:
        int: 0 if every value matches (within the tolerance), 1 otherwise
    """
    try:
        layouts = [_open_layout(first_path), _open_layout(second_path)]
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    first, second = layouts
    if first["dims"] != second["dims"]:
        print(f"ERROR: fdistribu dimensions differ: {first['dims']} and {second['dims']}")
        return 1
    for layout, other, path in ((first, second, first_path), (second, first, second_path)):
        if layout["shape"] is None:
            layout["shape"] = other["shape"] or _initconfig_shape(path, layout["dims"])
        if layout["shape"] is None:
            print(
                f"ERROR: global shape of {layout['label']} unknown: "
                "no GyselaX_initconfig.nc next to the files or in their parent folder"
            )
            return 1
    if first["shape"] != second["shape"]:
        print(f"ERROR: global shapes differ: {first['shape']} and {second['shape']}")
        return 1

    errors = []
    for layout in layouts:
        try:
            errors += _set_blocks(layout)
        except ValueError as exc:
            errors.append(f"{layout['label']}: {exc}")
    if errors:
        for err in errors[:20]:
            print(f"ERROR: {err}")
        print("Result           : DIFFERENT")
        return 1

    variable_errors = []
    for name in sorted(set(first["variables"]) & set(second["variables"])):
        message = _compare_variable(name, first["variables"][name], second["variables"][name])
        if message is None:
            continue
        if message.startswith("WARNING"):
            print(message)
        else:
            variable_errors.append(message)

    tile_shape = _tile_shape(layouts)
    tiles = [
        [slice(s, min(s + t, n)) for s, t, n in zip(starts, tile_shape, first["shape"])]
        for starts in itertools.product(*[range(0, n, t) for n, t in zip(first["shape"], tile_shape)])
    ]
    ngroups = min(len(tiles), max(20, 4 * jobs))
    groups = [tiles[i * len(tiles) // ngroups : (i + 1) * len(tiles) // ngroups] for i in range(ngroups)]
    if verbose:
        print(f"Comparing {len(tiles)} tiles of shape {tuple(tile_shape)} with {jobs} process(es)", flush=True)

    stats = {}

    def _merge(part, done):
        for key, (bad, abs_diff, rel_diff) in part.items():
            prev = stats.get(key, (0, 0.0, 0.0))
            stats[key] = (prev[0] + bad, max(prev[1], abs_diff), max(prev[2], rel_diff))
        if verbose:
            print(f"  {done}/{ngroups} groups of tiles compared", flush=True)

    tolerances = (absolute_tolerance, relative_tolerance)
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(_compare_tiles, first, second, group, *tolerances) for group in groups]
            for done, future in enumerate(as_completed(futures), start=1):
                _merge(future.result(), done)
    else:
        for done, group in enumerate(groups, start=1):
            _merge(_compare_tiles(first, second, group, *tolerances), done)

    n_bad = sum(v[0] for v in stats.values())
    max_abs = max((v[1] for v in stats.values()), default=0.0)
    max_rel = max((v[2] for v in stats.values()), default=0.0)
    if verbose and (first["per_rank"] or second["per_rank"]):
        side = 0 if first["per_rank"] else 1
        per_file = {}
        for key, (bad, abs_diff, rel_diff) in stats.items():
            prev = per_file.get(key[side], (0, 0.0, 0.0))
            per_file[key[side]] = (prev[0] + bad, max(prev[1], abs_diff), max(prev[2], rel_diff))
        for index in sorted(per_file):
            bad, abs_diff, rel_diff = per_file[index]
            print(
                f"  {layouts[side]['files'][index]}: {bad} values out of tolerance, "
                f"max abs diff {abs_diff:.3e}, max rel diff {rel_diff:.3e}"
            )

    print(f"First            : {first['label']} {dict(zip(first['dims'], first['shape']))}")
    print(f"Second           : {second['label']}")
    print(f"Values compared  : {math.prod(first['shape'])}")
    print(f"Out of tolerance : {n_bad}")
    print(f"Max abs diff     : {max_abs:.3e}")
    print(f"Max rel diff     : {max_rel:.3e}")
    for err in variable_errors:
        print(f"ERROR: {err}")
    if n_bad or variable_errors:
        print("Result           : DIFFERENT")
        return 1
    tolerance = absolute_tolerance is not None or relative_tolerance is not None
    print(f"Result           : {'IDENTICAL WITHIN TOLERANCE' if tolerance else 'IDENTICAL'}")
    return 0


def compare_fdistribu_main(args=None):
    """
    Compare two distribution functions, each saved in a single file or as one file per MPI process.
    """
    if args is None:
        parser = ArgumentParser(description="Compare two distribution functions saved in single or per-process files.")
        setup_compare_fdistribu_parser(parser)
        args = parser.parse_args()
    sys.exit(
        compare_fdistribu_files(args.first, args.second, args.verbose, args.absolute, args.relative, max(1, args.jobs))
    )


if __name__ == "__main__":
    main()
