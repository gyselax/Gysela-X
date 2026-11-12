"""
Command-line interface for Gysela-X utility python tools.

============================================================================
ADD NEW COMMANDS HERE
============================================================================
To add a new utils subcommand:
1. Create a new parser: new_parser = subparsers.add_parser("command_name", ...)
2. Add arguments: new_parser.set_default(func="function to be executed")

Example commands that could be added:
  - convert: File format conversion (see "copy_to_netcdf" command beneath as example)
============================================================================
"""

from argparse import ArgumentParser

from gyselax.common import run
from gyselax.diagnostics.copy_to_hdf5 import (
    main as copy_to_hdf5_main,
)
from gyselax.diagnostics.copy_to_hdf5 import (
    setup_copy_to_hdf5_parser,
)
from gyselax.diagnostics.copy_to_netcdf import (
    main as copy_to_netcdf_main,
)
from gyselax.diagnostics.copy_to_netcdf import (
    setup_copy_to_netcdf_parser,
)
from gyselax.utils.compare_files import (
    compare_fdistribu_main,
    setup_compare_fdistribu_parser,
    setup_compare_hdf5_parser,
)
from gyselax.utils.compare_files import (
    main as compare_hdf5_main,
)
from gyselax.utils.convert_f90 import main as convert_f90_main
from gyselax.utils.convert_f90 import setup_convert_f90_parser


def main():
    parser = ArgumentParser(description="Gysela-X utility tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    netcdf_parser = subparsers.add_parser("copy_to_netcdf", help="Copy data to NetCDF")
    setup_copy_to_netcdf_parser(netcdf_parser)
    netcdf_parser.set_defaults(func=copy_to_netcdf_main)

    hdf5_parser = subparsers.add_parser("copy_to_hdf5", help="Copy data to HDF5")
    setup_copy_to_hdf5_parser(hdf5_parser)
    hdf5_parser.set_defaults(func=copy_to_hdf5_main)

    compare_hdf5_parser = subparsers.add_parser("compare_hdf5", help="Compare HDF5 files")
    setup_compare_hdf5_parser(compare_hdf5_parser)
    compare_hdf5_parser.set_defaults(func=compare_hdf5_main)

    compare_fdistribu_parser = subparsers.add_parser(
        "compare_fdistribu", help="Compare per-process distribution function files with a single file"
    )
    setup_compare_fdistribu_parser(compare_fdistribu_parser)
    compare_fdistribu_parser.set_defaults(func=compare_fdistribu_main)

    convert_f90_parser = subparsers.add_parser("convert_f90", help="Convert Gysela f90 results")
    setup_convert_f90_parser(convert_f90_parser)
    convert_f90_parser.set_defaults(func=convert_f90_main)

    run(parser)


if __name__ == "__main__":
    main()
