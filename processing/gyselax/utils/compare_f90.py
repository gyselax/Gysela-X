"""
CLI Tool to compare with fortran results.

Usage :
    TBD
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt

from gyselax.diagnostics.Field import Field, _apply_selection, parse_str_select


def time_independent_keys(ds):
    """
    Return time time independent keys.
    """
    time_dims = [d for d in ds.dims if d.startswith("time")]
    return {k: da for k, da in ds.data_vars.items() if not any(td in da.dims for td in time_dims)}


def time_dependent_info(ds):
    """
    Return dict: key -> (dataarray, time_dim, time_values)
    """
    out = {}
    time_dims = [d for d in ds.dims if d.startswith("time")]

    for k, da in ds.data_vars.items():
        if ("iter" in k) or (k == "id_run"):
            continue
        tds = [td for td in time_dims if td in da.dims]
        if len(tds) == 0:
            continue
        td = tds[0]  # time dependent dim
        out[k] = (da, td, ds[td].values.tolist())
    return out


def _common_quantities(ds_f90, ds_cpp):
    """
    Split the quantities available in both datasets into time-dependent
    and time-independent (static) names, keeping only the ones common
    to `ds_f90` and `ds_cpp`.
    """
    dynamic = [q for q in ds_f90.time_dep_keys if q in ds_cpp.time_dep_keys]
    static = [k for k in time_independent_keys(ds_f90) if k in time_independent_keys(ds_cpp)]
    return dynamic, static


def _prompt_for_quantity(ds_f90, ds_cpp):
    """
    Prompt the user to select a quantity to compare among the ones common
    to both datasets.
    """
    dynamic, static = _common_quantities(ds_f90, ds_cpp)
    available = dynamic + static

    print("\nAvailable quantities for diagnostics:")
    for idx, q in enumerate(dynamic):
        print(f" - [{idx}] : {q}")
    for idx, q in enumerate(static, start=len(dynamic)):
        print(f" - [{idx}] : {q} (static)")

    while True:
        try:
            choice = int(input("Select the index of the quantity to use: "))
            if 0 <= choice < len(available):
                return available[choice]
            print("Invalid index, try again.")
        except ValueError:
            print("Please enter a valid integer.")


def is_time_dependent(field, quantity):
    """
    Return True if `quantity` has a time dimension in `field`, False if
    it is time independent (static).
    """
    try:
        field.time_dim_of(quantity)
        return True
    except ValueError:
        return False


def setup_compare_f90_parser(parser):
    """Setup the parser for the compare f90 command."""
    parser.add_argument(
        "-c",
        "--cpp",
        action="store",
        nargs="?",
        default="./",
        type=str,
        required=True,
        help="Path to the directory containing the c++ simulation.",
    )
    parser.add_argument(
        "-f",
        "--f90",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=True,
        help="Path to the directory containing the f90 simulation.",
    )
    parser.add_argument(
        "-s",
        "--select",
        action="store",
        nargs="?",
        default="",
        type=str,
        required=False,
        help="Position of the slice to extract (default: '')",
    )
    parser.add_argument(
        "-d", "--dataset", action="store", nargs="?", default=None, type=str, help="Name of the dataset to plot"
    )
    parser.add_argument(
        "--delta", action="store_true", help="Plot the variation (current-initial) instead of the absolute values."
    )
    parser.add_argument(
        "-o", "--output", action="store", nargs="?", default=None, type=str, help="output PNG/MP4 filename for the plot"
    )
    parser.add_argument(
        "--output_dir",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=False,
        help="Output directory (default : input_dir)",
    )
    parser.add_argument("--keys", action="store_true", help="Shows the keys stored in the hdf5 file.")
    parser.add_argument(
        "--no_cart", action="store_false", help="Whether the generated slice should be in cartesian coordinates"
    )


def main(args=None):
    """
    Compare c++ with f90 results.

    TODO:
        - Automatically convert the f90 folder if not in the right format
    """
    if args is None:
        parser = argparse.ArgumentParser(description="Compare c++ with f90 results")
        setup_compare_f90_parser(parser)
        args = parser.parse_args()

    cartesian_plot = args.no_cart

    if args.keys:
        ds_cpp = Field(args.cpp)
        ds_f90 = Field(args.f90)

        keys1 = time_independent_keys(ds_cpp)
        keys2 = time_independent_keys(ds_f90)
        common_static = {k: keys1[k] for k in keys1 if k in keys2}

        print("\nTime independent keys:")
        for key, da in common_static.items():
            dims_str = "{SCALAR}" if len(da.dims) == 0 else "{" + ", ".join(da.dims) + "}"
            print(f"/{key:<35} Variable {dims_str} Shape {da.shape}")

        dep1 = time_dependent_info(ds_cpp)
        dep2 = time_dependent_info(ds_f90)
        common_dep_keys = [k for k in dep1 if k in dep2]

        print("\nTime dependent keys:")
        for k in common_dep_keys:
            da1, td1, ts1 = dep1[k]
            _, _, ts2 = dep2[k]
            common_ts = sorted(set(ts1).intersection(ts2))
            time_dim = td1
            other_dims = [d for d in da1.dims if d != time_dim]
            dims_str = "{time" + (", " + ", ".join(other_dims) if other_dims else "") + "}"

            print(f"/{k:<35} Variable {dims_str}  Shape {da1.shape} Timesteps {common_ts}")

        sys.exit(0)

    ds_cpp = Field(args.cpp)
    ds_f90 = Field(args.f90)

    quantity = args.dataset or _prompt_for_quantity(ds_f90, ds_cpp)
    time_dependent = is_time_dependent(ds_cpp, quantity)

    str_select = args.select.replace(" ", "")
    dict_select = parse_str_select(str_select) if str_select else {}

    time_name = None
    timestep = None
    time_value = None

    if time_dependent:
        time_name = ds_cpp.time_dim_of(quantity)
        timestep = dict_select.pop("time", None)
        if timestep is None:
            raise ValueError(
                f"{quantity!r} is time dependent; please provide a time selection, " 'e.g. -s "time=<index or value>".'
            )
        time_value = ds_cpp[time_name][timestep].values if isinstance(timestep, int) else timestep
    elif "time" in dict_select:
        warnings.warn(
            f"{quantity!r} is time independent; ignoring the 'time' selection.",
            UserWarning,
        )
        dict_select.pop("time", None)

    str_select_ok = "_".join(f"{k}eq{v}" for k, v in dict_select.items())

    ds_cpp_slice = _apply_selection(ds_cpp[quantity], dict_select)
    ds_f90_slice = _apply_selection(ds_f90[quantity], dict_select)

    display_quantity = quantity
    if args.delta:
        if time_name is None:
            warnings.warn(
                f"{quantity!r} is time independent; '--delta' has no time axis to compare "
                "against and will be ignored.",
                UserWarning,
            )
        else:
            ds_f90_slice = ds_f90_slice - ds_f90_slice.isel({time_name: 0})
            ds_cpp_slice = ds_cpp_slice - ds_cpp_slice.isel({time_name: 0})
            display_quantity = rf"$\Delta$ {quantity}"
    if time_name is not None:
        ds_cpp_slice = (
            ds_cpp_slice.isel({time_name: timestep})
            if isinstance(timestep, int)
            else ds_cpp_slice.sel({time_name: timestep}, method="nearest")
        )
        ds_f90_slice = (
            ds_f90_slice.isel({time_name: timestep})
            if isinstance(timestep, int)
            else ds_f90_slice.sel({time_name: timestep}, method="nearest")
        )

    if cartesian_plot:
        if "tor1" not in dict_select and "tor2" not in dict_select:
            ds_cpp_slice = ds_cpp_slice.assign_coords(
                R=(("tor1", "tor2"), ds_cpp["R_coord"].values),
                Z=(("tor1", "tor2"), ds_cpp["Z_coord"].values),
            )
            ds_f90_slice = ds_f90_slice.assign_coords(
                R=(("tor1", "tor2"), ds_f90["R_coord"].values),
                Z=(("tor1", "tor2"), ds_f90["Z_coord"].values),
            )
        else:
            warnings.warn(
                "Current dimension selection doesn't allow for cartesian plots. "
                "Remove tor1 or tor2 from the selection.",
                UserWarning,
            )
            cartesian_plot = False

    has_species = "species" in ds_cpp_slice.dims and ds_cpp_slice.sizes["species"] > 1
    n_rows = 2 if has_species else 1

    non_species_dims = [d for d in ds_cpp_slice.dims if d != "species"]
    is_1d = len(non_species_dims) == 1

    _, axs = plt.subplots(
        n_rows,
        1 if is_1d else 2,
        figsize=(9 if is_1d else 18, 9 * n_rows),
        squeeze=False,
    )
    plot_kwargs = {"x": "R", "y": "Z"} if (cartesian_plot and not is_1d) else {}

    def _minmax_label(label, data):
        return f"{label}: min={float(data.min()):.4g}, max={float(data.max()):.4g}"

    def _plot_row_2d(row, f90_data, cpp_data, title_suffix=""):
        f90_data.plot.pcolormesh(
            ax=axs[row][0],
            **plot_kwargs,
            cmap="viridis",
            add_colorbar=True,
            cbar_kwargs={"label": display_quantity},
        )
        cpp_data.plot.pcolormesh(
            ax=axs[row][1],
            **plot_kwargs,
            cmap="viridis",
            add_colorbar=True,
            cbar_kwargs={"label": display_quantity},
        )
        axs[row][0].set_title(_minmax_label(f"F90{title_suffix}", f90_data))
        axs[row][1].set_title(_minmax_label(f"C++{title_suffix}", cpp_data))

    def _plot_row_1d(row, f90_data, cpp_data, title_suffix=""):
        ax = axs[row][0]
        f90_data.plot(ax=ax, label=_minmax_label("F90", f90_data), marker="+")
        cpp_data.plot(ax=ax, label=_minmax_label("C++", cpp_data), marker="+")
        ax.set_title(f"{quantity}{title_suffix}")
        ax.legend()

    _plot_row = _plot_row_1d if is_1d else _plot_row_2d

    if has_species:
        for species in range(2):
            _plot_row(
                species,
                ds_f90_slice.isel(species=species),
                ds_cpp_slice.isel(species=species),
                title_suffix=f" (species={species})",
            )
    else:
        _plot_row(0, ds_f90_slice, ds_cpp_slice)

    if args.output is None:
        base_dir = Path(args.output_dir) if args.output_dir else Path(args.cpp)
        parts = ["compare_f90", quantity]
        if str_select_ok:
            parts.append(str_select_ok)
        if time_value is not None:
            parts.append(f"t{time_value:.3f}")
        filename = "_".join(parts) + ".png"

    else:
        output = Path(args.output)

        if output.parent == Path("."):
            base_dir = Path(args.output_dir) if args.output_dir else Path(args.cpp)
            filename = output.name
        else:
            base_dir = output.parent
            filename = output.name

    if args.delta:
        filename = f"delta_{filename}"

    base_dir.mkdir(parents=True, exist_ok=True)

    figname = base_dir / filename
    plt.savefig(figname)
    print(f"--> Figure saved in: {figname.resolve()}")


if __name__ == "__main__":

    main()
