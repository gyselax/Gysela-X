import time
from Field import *
import argparse
import tracemalloc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a specific quantity to VTK format")
    parser.add_argument(
        "--data_tor2",
        required = True,
        type = str,
        help = "Path to the hdf5 file containing the export quantities including tor2"
    )
    parser.add_argument(
        "--str_select",
        required = False,
        type = str,
        default = 'species=0,timestep=0',
        help = "String to select a specific slice in the data file, e.g. species=1,tor1=0,tor2=0"
    )
    parser.add_argument(
        "--cartesian",
        action="store_true",
        help = "Whether the generated slice should be in cartesian coordinates (if at all possible)"
    )
    parser.add_argument(
        "--data_tor3",
        required = True,
        type = str,
        help = "Path to the hdf5 file containing the export quantities including tor3"
    )
    args = parser.parse_args()

    print('\n---- Field Diagnostic - Tor 2 ----')
    str_select = args.str_select
    dict_select = {
        key: int(value)
        for key, value in (pair.split('=') for pair in str_select.split(',') if '=' in pair)
    }
    tracemalloc.start()
    field_tor2 = Field(args.data_tor2)
    tmp = field_tor2.load(timestep=0,select_dims=dict_select)
    start = time.time()
    field_tor2.plot_slice_str(args.str_select, cartesian_coords = args.cartesian)
    end = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Peak memory usage: {peak / 1024 / 1024:.2f} MB and plot slice method took {end-start} seconds.")
    Field.plot_poloidal_CS_profiles(field_tor2)
    Field.compare_slice("species=0,tor1=0,tor2=0,timestep1=0,timestep2=2", args.data_tor2)

    print('\n---- Field Diagnostic Tor 3 ----')
    tracemalloc.start()
    start = time.time()
    field_tor3 = Field(args.data_tor3)
    field_tor3.export_to_vtk()
    end = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Peak memory usage: {peak / 1024 / 1024:.2f} MB and export to vtk method took {end-start} seconds.")
