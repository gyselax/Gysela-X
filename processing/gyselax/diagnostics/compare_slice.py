"""
CLI Tool to compare slices from the simulation data.

Usage :
        python compare_slice.py -i <input_dir_1> -j <input_dir_2>  -s <select> -d <dataset> -o <output>
"""

import argparse
import sys

import matplotlib.pyplot as plt

from gyselax.diagnostics.Field import Field


def time_independent_keys(field):
    time_dims = [d for d in field.dims if d.startswith("time")]
    return {k: da for k, da in field.data_vars.items() if not any(td in da.dims for td in time_dims)}


def time_dependent_info(field):
    """
    Return dict: key -> (dataarray, time_dim, time_values)
    """
    out = {}
    time_dims = [d for d in field.dims if d.startswith("time")]

    for k, da in field.data_vars.items():
        if ("iter" in k) or (k == "id_run"):
            continue
        tds = [td for td in time_dims if td in da.dims]
        if len(tds) == 0:
            continue
        td = tds[0]  # time dependent dim
        out[k] = (da, td, field[td].values.tolist())
    return out


def setup_compare_slice_parser(parser):
    """Setup the parser for the compare slice command."""
    parser.add_argument(
        "-i",
        "--input_dir_1",
        action="store",
        nargs="?",
        default="./",
        type=str,
        required=False,
        help="Path to the directory containing the simulation's results (default : ./)",
    )
    parser.add_argument(
        "-j",
        "--input_dir_2",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=False,
        help="Path to the directory containing the simulation's results (default : None)",
    )
    parser.add_argument(
        "-s",
        "--select",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=False,
        help="Position of the slice to extract (default: '')",
    )
    parser.add_argument(
        "-d", "--dataset", action="store", nargs="?", default=None, type=str, help="Name of the dataset to plot"
    )
    parser.add_argument(
        "-o", "--output", action="store", nargs="?", default=None, type=str, help="output PNG/MP4 filename for the plot"
    )
    parser.add_argument("--keys", action="store_true", help="Shows the keys stored in the hdf5 file.")
    parser.add_argument(
        "--no_cart", action="store_false", help="Whether the generated slice should be in cartesian coordinates"
    )
    parser.add_argument(
        "--delta", action="store_true", help="Use the variation (current-initial) instead of the absolute values."
    )


def main(args=None):
    """Main function for compare slice."""
    if args is None:
        parser = argparse.ArgumentParser(description="Compare slices from 5D distribution function")
        setup_compare_slice_parser(parser)
        args = parser.parse_args()

    if args.keys:
        field1 = Field(args.input_dir_1)
        if args.input_dir_2 is not None:
            field2 = Field(args.input_dir_2)
        else:
            field1._keys()
            sys.exit(0)

        keys1 = time_independent_keys(field1)
        keys2 = time_independent_keys(field2)
        common_static = {k: keys1[k] for k in keys1 if k in keys2}

        print("\nTime dependent keys:")
        for key, da in common_static.items():
            dims_str = "{SCALAR}" if len(da.dims) == 0 else "{" + ", ".join(da.dims) + "}"
            print(f"/{key:<35} Variable {dims_str} Shape {da.shape}")

        dep1 = time_dependent_info(field1)
        dep2 = time_dependent_info(field2)
        common_dep_keys = [k for k in dep1 if k in dep2]

        print("\nTime dependent keys:")
        for k in common_dep_keys:
            da1, td1, ts1 = dep1[k]
            _, _td2, ts2 = dep2[k]
            common_ts = sorted(set(ts1).intersection(ts2))
            time_dim = td1
            other_dims = [d for d in da1.dims if d != time_dim]
            dims_str = "{time" + (", " + ", ".join(other_dims) if other_dims else "") + "}"

            print(f"/{k:<35} Variable {dims_str}  Shape {da1.shape} Timesteps {common_ts}")

        sys.exit(0)

    if args.select is None:
        field = Field(args.input_dir_1)
        n_species = field["species"].shape[0]
        vpar_idx = int(field["vpar"].shape[0] / 2)

        if "time_diag" not in field[args.dataset].dims and "time_fdistribu" not in field[args.dataset].dims:
            print(
                f"In order to compare {args.dataset}, please select at least one dimension from {field[args.dataset].dims}"
            )
            sys.exit(0)

        dim_keys = [
            ("time_diag", "tor1", "tor2"),
            ("time_diag", "species", "tor1", "tor2"),
            ("time_fdistribu", "species", "tor1", "tor2", "vpar", "mu"),
        ]
        timestep_1 = 0
        if args.input_dir_2 is not None:
            selects_and_shapes = [
                ([f"time={timestep_1}"], {"nrows": 1, "ncols": 3, "figsize": (20, 5)}),
                (
                    [f"species={s},time={timestep_1}" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 3, "figsize": (25, 10)},
                ),
                (
                    [f"species={s},time={timestep_1},vpar={vpar_idx},mu=0" for s in range(n_species)]
                    + [f"species={s},time={timestep_1},tor1=0,tor2=0" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 6, "figsize": (35, 10)},
                ),
            ]
        else:
            timestep_2 = -1
            selects_and_shapes = [
                ([f"time1={timestep_1},time2={timestep_2}"], {"nrows": 1, "ncols": 3, "figsize": (20, 5)}),
                (
                    [f"species={s},time1={timestep_1},time2={timestep_2}" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 3, "figsize": (25, 10)},
                ),
                (
                    [
                        f"species={s},time1={timestep_1},time2={timestep_2},vpar={vpar_idx},mu=0"
                        for s in range(n_species)
                    ]
                    + [f"species={s},time1={timestep_1},time2={timestep_2},tor1=0,tor2=0" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 6, "figsize": (35, 10)},
                ),
            ]

        dims_state_dict = {dims: val for dims, val in zip(dim_keys, selects_and_shapes)}
        # 3D geometries: same plots in the tor3=0 plane
        for dims, (selects, shape) in list(dims_state_dict.items()):
            if "tor1" in dims and "tor3" not in dims:
                dims_3d = dims[: dims.index("tor1")] + ("tor3",) + dims[dims.index("tor1") :]
                dims_state_dict.setdefault(dims_3d, ([f"{s},tor3=0" if s else "tor3=0" for s in selects], shape))

        q_dims = field[args.dataset].dims
        if q_dims not in dims_state_dict:
            print(f"No default slices for {args.dataset} with dimensions {q_dims}: select a slice with -s")
            sys.exit(1)
        str_selects, shape_dict = dims_state_dict[q_dims]
        fig, axs = plt.subplots(**shape_dict)
        axs = axs.flatten()

        for i, str_select in enumerate(str_selects):
            ax_group = axs[i * 3 : (i + 1) * 3]
            if args.input_dir_2 is None:
                field.compare_slice(
                    str_select,
                    args.input_dir_1,
                    quantity=args.dataset,
                    axs=ax_group,
                    cartesian_coords=args.no_cart,
                    delta=args.delta,
                )
            else:
                field.compare_slice(
                    str_select,
                    args.input_dir_1,
                    dir2=args.input_dir_2,
                    quantity=args.dataset,
                    axs=ax_group,
                    cartesian_coords=args.no_cart,
                    delta=args.delta,
                )

        output = f"combined_compared_plot_{args.dataset}.png" if args.output is None else args.output
        fig.savefig(output)
        print(f"--> Subplots saved : {output}")
        sys.exit(0)

    if args.input_dir_2 is None:
        if args.dataset is None:
            Field.compare_slice(
                args.select, args.input_dir_1, figname=args.output, cartesian_coords=args.no_cart, delta=args.delta
            )
        else:
            Field.compare_slice(
                args.select,
                args.input_dir_1,
                quantity=args.dataset,
                figname=args.output,
                cartesian_coords=args.no_cart,
                delta=args.delta,
            )
    else:
        if args.dataset is None:
            Field.compare_slice(
                args.select,
                args.input_dir_1,
                dir2=args.input_dir_2,
                figname=args.output,
                cartesian_coords=args.no_cart,
                delta=args.delta,
            )
        else:
            Field.compare_slice(
                args.select,
                args.input_dir_1,
                dir2=args.input_dir_2,
                quantity=args.dataset,
                figname=args.output,
                cartesian_coords=args.no_cart,
                delta=args.delta,
            )


if __name__ == "__main__":

    main()
