"""
CLI Tool to extract a slice from the simulation data.

Usage :
        python extract_slice.py -i <input_file>  -s <select> -o <output> -d <dataset>
"""
from Field import Field # pylint: disable=import-error
from netCDF4 import Dataset # pylint: disable=no-name-in-module
import matplotlib.pyplot as plt
import numpy as np
import argparse
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract slice from 5D distribution function")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.nc',
                        type=str,
                        required=False,
                        help='NetCDF4 IO file (default:GyselaX_io.nc)')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help="Position of the slice to extract")
    parser.add_argument('-o','--output',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        required=False,
                        help='output PNG/MP4 filename for the plot')
    parser.add_argument('-d','--dataset',
                        action='store',
                        nargs='?',
                        default=None,
                        type=str,
                        help='Name of the dataset to plot')
    parser.add_argument("--keys",
                        action="store_true",
                        help = 'Shows the keys stored in the hdf5 file')
    parser.add_argument("--no_cart",
                        action="store_false",
                        help = "Whether the generated slice should be in cartesian coordinates")


    args = parser.parse_args()

    if args.keys:
        with Dataset(args.input_file, "r") as ds:
            print("\nTime independent keys available:")
            for key, var in ds.variables.items():
                if key.startswith("timestep"):
                    continue
                dims = var.dimensions
                dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                print(f"/{key:<35} Variable {dims_str}")

            print("\nTime dependent quantities available:")
            if "timestep00000" in ds.groups:
                group = ds.groups["timestep00000"]
                for q, var in group.variables.items():
                    dims = var.dimensions
                    dims_str = "{SCALAR}" if len(dims) == 0 else ("{" + ", ".join(dims) + "}")
                    print(f"/{q:<35} Variable {dims_str}")
            else:
                print("None")
        sys.exit(0)
    
    if args.dataset is None:
        print("Choose a dataset contained in the NetCDF4 file. To list available quantities, use '--keys'")
        sys.exit(0)

    if args.select is None:
        field = Field(args.input_file)
        n_species = field.load(quantity="species").shape[0]
        vpar_idx = int(field.load(quantity="vpar").shape[0] / 2)

        dim_keys = [
                ('time', 'tor1', 'tor2'),
                ('time', 'species', 'tor1', 'tor2'),
                ('time', 'species', 'tor1', 'tor2', 'vpar', 'mu')
        ]
        timestep_0 = field.quantity_timesteps[args.dataset][0]
        selects_and_shapes = [
                ([f"timestep={timestep_0}"], {"nrows" : 1, "ncols": 1, "figsize" : (8,8)}),
                ([f"species={s},timestep={timestep_0}" for s in range(n_species)], {"nrows": 1, "ncols": n_species, "figsize" : (16,8)}),
                ([f"species={s},timestep={timestep_0},vpar={vpar_idx},mu=0" for s in range(n_species)]
                    + [f"species={s},timestep={timestep_0},tor1=0,tor2=0" for s in range(n_species)],{"nrows": 2, "ncols": n_species, "figsize" : (16,16)})
        ]

        dims_state_dict = {dims: val for dims, val in zip(dim_keys, selects_and_shapes)}

        q_dims = field.load(quantity=args.dataset).dims
        str_selects, shape_dict = dims_state_dict[q_dims]
        fig, axs = plt.subplots(**shape_dict)
        axs = np.ravel(axs)

        for ax, str_select in zip(axs, str_selects):
            field.plot_slice(args.dataset, str_select=str_select, ax=ax, cartesian_coords = args.no_cart)

        output = "combined_plot.png" if args.output is None else args.output
        fig.savefig(output)
        print(f"--> Subplots saved : {output}")
        sys.exit(0)

    field_diag = Field(args.input_file)
    field_diag.plot_slice(args.dataset, str_select=args.select, figname = args.output, cartesian_coords = args.no_cart)
