"""
CLI Tool to compare slices from the simulation data.

Usage :
        python extract_slice.py -i <input_file_1> -j <input_file_2>  -s <select> -d <dataset> -o <output>
"""

import argparse
import sys
from itertools import chain
from Field import Field
import matplotlib.pyplot as plt
from netCDF4 import Dataset  # pylint: disable=no-name-in-module,import-error

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare slices from 5D distribution function")
    parser.add_argument(
        "-i",
        "--input_file_1",
        action="store",
        nargs="?",
        default="GyselaX_io.nc",
        type=str,
        required=False,
        help="NetCDF4 IO file (default: GyselaX_io.nc)",
    )
    parser.add_argument(
        "-j",
        "--input_file_2",
        action="store",
        nargs="?",
        default=None,
        type=str,
        required=False,
        help="NetCDF4 IO file (default: GyselaX_io.nc)",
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

    args = parser.parse_args()

    if args.keys:
        with Dataset(args.input_file_1, "r") as ds1:
            keys = list(chain(ds1.variables.keys(), ds1.groups.keys()))

            if args.input_file_2 is not None:
                with Dataset(args.input_file_2, "r") as ds2:
                    keys2 = list(chain(ds2.variables.keys(), ds2.groups.keys()))
                    keys = [k for k in keys if k in keys2]

            print("\nTime independent keys available:")
            for key in keys:
                if key.startswith("timestep"):
                    continue

                if key in ds1.variables:
                    var = ds1.variables[key]
                    dims = var.dimensions
                    dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                    print(f"/{key:<35} Variable {dims_str}")

                elif key in ds1.groups:
                    print(f"/{key:<35} Group")

        with Dataset(args.input_file_1, "r") as ds1:
            if "timestep00000" in ds1.groups:
                quantities = list(
                    chain(ds1.groups["timestep00000"].variables.keys(), ds1.groups["timestep00000"].groups.keys())
                )
            else:
                quantities = []

            if args.input_file_2 is not None:
                with Dataset(args.input_file_2, "r") as ds2:
                    if "timestep00000" in ds2.groups:
                        quantities2 = list(
                            chain(
                                ds2.groups["timestep00000"].variables.keys(), ds2.groups["timestep00000"].groups.keys()
                            )
                        )
                        quantities = [q for q in quantities if q in quantities2]
                    else:
                        quantities = []

            print("\nTime dependent quantities available:")
            for q in quantities:
                if q in ds1.groups["timestep00000"].variables:
                    var = ds1.groups["timestep00000"].variables[q]
                    dims = var.dimensions
                    dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                    print(f"/{q:<35} Variable {dims_str}")

                elif q in ds1.groups["timestep00000"].groups:
                    print(f"/{q:<35} Group")

        sys.exit(0)

    if args.select is None:
        field = Field(args.input_file_1)
        n_species = field.load(quantity="species").shape[0]
        vpar_idx = int(field.load(quantity="vpar").shape[0] / 2)

        dim_keys = [
            ("time", "tor1", "tor2"),
            ("time", "species", "tor1", "tor2"),
            ("time", "species", "tor1", "tor2", "vpar", "mu"),
        ]
        timestep_1 = field.quantity_timesteps[args.dataset][0]
        if args.input_file_2 is not None:
            selects_and_shapes = [
                ([f"timestep={timestep_1}"], {"nrows": 1, "ncols": 3, "figsize": (15, 5)}),
                (
                    [f"species={s},timestep={timestep_1}" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 3, "figsize": (20, 10)},
                ),
                (
                    [f"species={s},timestep={timestep_1},vpar={vpar_idx},mu=0" for s in range(n_species)]
                    + [f"species={s},timestep={timestep_1},tor1=0,tor2=0" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 6, "figsize": (30, 10)},
                ),
            ]
        else:
            timestep_2 = field.quantity_timesteps[args.dataset][-1]
            selects_and_shapes = [
                ([f"timestep1={timestep_1},timestep2={timestep_2}"], {"nrows": 1, "ncols": 3, "figsize": (15, 5)}),
                (
                    [f"species={s},timestep1={timestep_1},timestep2={timestep_2}" for s in range(n_species)],
                    {"nrows": n_species, "ncols": 3, "figsize": (20, 10)},
                ),
                (
                    [
                        f"species={s},timestep1={timestep_1},timestep2={timestep_2},vpar={vpar_idx},mu=0"
                        for s in range(n_species)
                    ]
                    + [
                        f"species={s},timestep1={timestep_1},timestep2={timestep_2},tor1=0,tor2=0"
                        for s in range(n_species)
                    ],
                    {"nrows": n_species, "ncols": 6, "figsize": (30, 10)},
                ),
            ]

        dims_state_dict = {dims: val for dims, val in zip(dim_keys, selects_and_shapes)}

        q_dims = field.load(quantity=args.dataset).dims
        str_selects, shape_dict = dims_state_dict[q_dims]
        fig, axs = plt.subplots(**shape_dict)
        axs = axs.flatten()

        for i, str_select in enumerate(str_selects):
            ax_group = axs[i * 3 : (i + 1) * 3]
            if args.input_file_2 is None:
                field.compare_slice(
                    str_select, args.input_file_1, quantity=args.dataset, axs=ax_group, cartesian_coords=args.no_cart
                )
            else:
                field.compare_slice(
                    str_select,
                    args.input_file_1,
                    file2=args.input_file_2,
                    quantity=args.dataset,
                    axs=ax_group,
                    cartesian_coords=args.no_cart,
                )

        output = f"combined_compared_plot_{args.dataset}.png" if args.output is None else args.output
        fig.savefig(output)
        print(f"--> Subplots saved : {output}")
        sys.exit(0)

    if args.input_file_2 is None:
        if args.dataset is None:
            Field.compare_slice(
                args.select, file1=args.input_file_1, figname=args.output, cartesian_coords=args.no_cart
            )
        else:
            Field.compare_slice(
                args.select,
                file1=args.input_file_1,
                quantity=args.dataset,
                figname=args.output,
                cartesian_coords=args.no_cart,
            )
    else:
        if args.dataset is None:
            Field.compare_slice(
                args.select,
                file1=args.input_file_1,
                file2=args.input_file_2,
                figname=args.output,
                cartesian_coords=args.no_cart,
            )
        else:
            Field.compare_slice(
                args.select,
                file1=args.input_file_1,
                file2=args.input_file_2,
                quantity=args.dataset,
                figname=args.output,
                cartesian_coords=args.no_cart,
            )
