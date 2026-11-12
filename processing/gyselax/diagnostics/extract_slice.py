"""
CLI Tool to extract a slice from the simulation data.

Usage :
        python extract_slice.py -i <input_file>  -s <select> -o <output> -d <dataset>
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from gyselax.diagnostics.Field import Field


def setup_extract_slice_parser(parser):
    """Setup the parser for the extract slice command."""
    parser.add_argument(
        "-i",
        "--input_dir",
        action="store",
        nargs="?",
        default="./",
        type=str,
        required=False,
        help="Path to the folder containing the NetCDF4 files (default : ./)",
    )
    parser.add_argument(
        "-s",
        "--select",
        action="store",
        nargs="?",
        default=None,
        type=str,
        help=(
            "Specify the slice to extract as comma-separated 'dim=value' pairs.\n"
            "Integers denote indices (-1 for the last index), while floats denote coordinate values.\n"
            "Omitting 'time' will generate an animation.\n"
            "Example: -s 'time=-1,species=0,vpar=0.1,mu=5'\n"
            "Default: None -> the script automatically generates a grid of representative subplots\n"
            "based on the dataset's dimensions. "
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=False,
        help="output PNG/MP4 filename for the plot",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        action="store",
        nargs="?",
        default=None,
        type=str,
        help="Target variable to plot. Run with --keys to view all available variable names.",
    )
    parser.add_argument(
        "--keys",
        action="store_true",
        help="Display all available variable keys stored in the NetCDF4 files (and associated dimensions, shape, timesteps).",
    )
    parser.add_argument(
        "--no_cart", action="store_false", help="Whether the generated slice should be in cartesian coordinates"
    )
    parser.add_argument(
        "--interp",
        action="store",
        default="bicubic",
        type=str,
        required=False,
        help="Interpolation method to use (None, bicubic, gaussian, spline16, spline36, quadratic) (default: bicubic)",
    )
    parser.add_argument(
        "--delta", action="store_true", help="Plot the variation (current-initial) instead of the absolute values."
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


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(
            description="Extract slices from 5D distribution function", formatter_class=argparse.RawTextHelpFormatter
        )
        setup_extract_slice_parser(parser)
        args = parser.parse_args()

    if args.keys:
        diag = Field(args.input_dir)
        diag._keys()
        sys.exit(0)

    if args.dataset is None:
        print("Choose a dataset contained in the NetCDF4 file. To list available quantities, use '--keys'")
        sys.exit(0)

    if args.select is None:
        field = Field(args.input_dir)
        n_species = field["species"].shape[0]
        n_metric1 = field.dims.get("metric1", 1)
        n_metric2 = field.dims.get("metric2", 1)
        vpar_idx = int(field["vpar"].shape[0] / 2)

        dim_keys = [
            ("tor1", "tor2"),
            ("metric1", "tor1", "tor2"),
            ("metric1", "metric2", "tor1", "tor2"),
            ("time_diag", "tor1", "tor2"),
            ("time_diag", "species", "tor1", "tor2"),
            ("time_fdistribu", "species", "tor1", "tor2", "vpar", "mu"),
        ]
        timestep_0 = 0
        selects_and_shapes = [
            ([""], {"nrows": 1, "ncols": 1, "figsize": (8, 8)}),
            ([f"metric1={m}" for m in range(n_metric1)], {"nrows": 1, "ncols": n_metric1, "figsize": (24, 8)}),
            (
                [f"metric1={m1},metric2={m2}" for m1 in range(n_metric1) for m2 in range(n_metric2)],
                {"nrows": n_metric2, "ncols": n_metric1, "figsize": (24, 20)},
            ),
            ([f"time={timestep_0}"], {"nrows": 1, "ncols": 1, "figsize": (8, 8)}),
            (
                [f"species={s},time={timestep_0}" for s in range(n_species)],
                {"nrows": 1, "ncols": n_species, "figsize": (20, 8)},
            ),
            (
                [f"species={s},time={timestep_0},vpar={vpar_idx},mu=0" for s in range(n_species)]
                + [f"species={s},time={timestep_0},tor1=0,tor2=0" for s in range(n_species)],
                {"nrows": 2, "ncols": n_species, "figsize": (20, 16)},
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
        axs = np.ravel(axs)

        for ax, str_select in zip(axs, str_selects):
            field.plot_slice(
                args.dataset, str_select=str_select, ax=ax, cartesian_coords=args.no_cart, interpolation=args.interp
            )

        output = f"combined_plot_{args.dataset}.png" if args.output is None else args.output
        if os.path.dirname(output) == "":
            base_dir = args.output_dir if args.output_dir is not None else args.input_dir
            os.makedirs(base_dir, exist_ok=True)
            output_path = os.path.join(base_dir, output)
        else:
            output_path = output
        fig.savefig(output_path)
        print(f"--> Subplots saved : {output_path}")
        sys.exit(0)

    if args.output is None:
        figname = None
        base_dir = args.output_dir if args.output_dir is not None else args.input_dir
    elif os.path.dirname(args.output) == "":
        figname = args.output
        base_dir = args.output_dir if args.output_dir is not None else args.input_dir
    else:
        base_dir, figname = os.path.split(args.output)

    os.makedirs(base_dir, exist_ok=True)

    field_diag = Field(args.input_dir)
    field_diag.plot_slice(
        args.dataset,
        str_select=args.select,
        figname=figname,
        output_dir=base_dir,
        cartesian_coords=args.no_cart,
        interpolation=args.interp,
        delta=args.delta,
    )


if __name__ == "__main__":

    main()
