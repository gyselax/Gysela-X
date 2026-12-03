"""
Command-line interface for Gysela-X python tools.

============================================================================
ADD NEW COMMANDS HERE
============================================================================
To add a new subcommand (e.g., initialisation, diagnostics, etc.):
1. Create a new parser: new_parser = subparsers.add_parser("command_name", ...)
2. Add arguments: new_parser.add_argument(...)

Example commands that could be added:
  - initialisation: Initialisation tools (see "init" command above as example)
  - diagnostics: Diagnostic tools and analysis
  - analysis: Post-processing analysis
  - plot: Visualisation tools
  - convert: File format conversion
============================================================================
"""

import argparse
from argparse import ArgumentParser

from gyselax.diagnostics.compare_slice import main as compare_main
from gyselax.diagnostics.compare_slice import setup_compare_slice_parser
from gyselax.diagnostics.conservation import main as conservation_main
from gyselax.diagnostics.conservation import setup_conservation_parser
from gyselax.diagnostics.conservation_2d import main as conservation_2d_main
from gyselax.diagnostics.conservation_2d import setup_conservation_2d_parser
from gyselax.diagnostics.copy_to_hdf5 import main as copy_to_hdf5_main
from gyselax.diagnostics.copy_to_hdf5 import setup_copy_to_hdf5_parser
from gyselax.diagnostics.copy_to_netcdf import main as copy_to_netcdf_main
from gyselax.diagnostics.copy_to_netcdf import setup_copy_to_netcdf_parser
from gyselax.diagnostics.extract_slice import main as extract_main
from gyselax.diagnostics.extract_slice import setup_extract_slice_parser
from gyselax.diagnostics.GAM_dynamics import main as GAM_dynamics_main
from gyselax.diagnostics.GAM_dynamics import setup_GAM_dynamics_parser
from gyselax.initialisation.gyselaX_init import main as init_main
from gyselax.initialisation.gyselaX_init import setup_init_parser
from gyselax.utils.compare_f90 import main as compare_f90_main
from gyselax.utils.compare_f90 import setup_compare_f90_parser
from gyselax.utils.convert_f90 import main as convert_f90_main
from gyselax.utils.convert_f90 import setup_convert_f90_parser


def main():
    """Main entry point for gyselax command."""
    parser = ArgumentParser(description="Gysela-X python tools", formatter_class=argparse.RawTextHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", title="Available commands", required=False)

    # ============================================================================
    # INITIALISATION COMMANDS
    # ============================================================================
    # Add init subcommand
    init_description = "Initialisation of GyselaX"
    init_parser = subparsers.add_parser(
        "init", description=init_description, help=init_description, formatter_class=argparse.RawTextHelpFormatter
    )
    setup_init_parser(init_parser)
    init_parser.set_defaults(func=init_main)

    # ============================================================================
    # DIAGNOSTICS COMMANDS
    # ============================================================================
    diagnostics_description = "Diagnostics of GyselaX"
    diagnostics_parser = subparsers.add_parser(
        "diagnostics",
        description=diagnostics_description,
        help=diagnostics_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    diag_subparser = diagnostics_parser.add_subparsers(dest="diag_command", required=True)

    compare_description = "Compare slices"
    compare_parser = diag_subparser.add_parser(
        "compare_slice",
        description=compare_description,
        help=compare_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_compare_slice_parser(compare_parser)
    compare_parser.set_defaults(func=compare_main)

    compare_f90_description = "compares Gysela Fortran results"
    compare_f90_parser = diag_subparser.add_parser(
        "compare_f90", description=compare_f90_description, help=compare_f90_description
    )
    setup_compare_f90_parser(compare_f90_parser)
    compare_f90_parser.set_defaults(func=compare_f90_main)

    extract_description = "Extract, export & plot slices"
    extract_parser = diag_subparser.add_parser(
        "extract_slice",
        description=extract_description,
        help=extract_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_extract_slice_parser(extract_parser)
    extract_parser.set_defaults(func=extract_main)

    GAM_dynamics_description = "GAM Dynamics"
    GAM_dynamics_parser = diag_subparser.add_parser(
        "GAM_dynamics",
        description=GAM_dynamics_description,
        help=GAM_dynamics_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_GAM_dynamics_parser(GAM_dynamics_parser)
    GAM_dynamics_parser.set_defaults(func=GAM_dynamics_main)

    conservation_description = "Conservation laws diagnostics"
    conservation_parser = diag_subparser.add_parser(
        "conservation",
        description=conservation_description,
        help=conservation_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_conservation_parser(conservation_parser)
    conservation_parser.set_defaults(func=conservation_main)

    conservation_2d_description = "Conservation laws diagnostics in 2D poloidal plane (R,Z)"
    conservation_2d_parser = diag_subparser.add_parser(
        "conservation_2d",
        description=conservation_2d_description,
        help=conservation_2d_description,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_conservation_2d_parser(conservation_2d_parser)
    conservation_2d_parser.set_defaults(func=conservation_2d_main)

    # ============================================================================
    # UTILS COMMANDS
    # ============================================================================
    copy_to_netcdf_description = "Copies data to NetCDF4 format"
    copy_to_netcdf_parser = subparsers.add_parser(
        "copy_to_netcdf", description=copy_to_netcdf_description, help=copy_to_netcdf_description
    )
    setup_copy_to_netcdf_parser(copy_to_netcdf_parser)
    copy_to_netcdf_parser.set_defaults(func=copy_to_netcdf_main)

    copy_to_hdf5_description = "Copies data to HDF5 format"
    copy_to_hdf5_parser = subparsers.add_parser(
        "copy_to_hdf5", description=copy_to_hdf5_description, help=copy_to_hdf5_description
    )
    setup_copy_to_hdf5_parser(copy_to_hdf5_parser)
    copy_to_hdf5_parser.set_defaults(func=copy_to_hdf5_main)

    convert_f90_description = "Converts Gysela Fortran results"
    convert_f90_parser = subparsers.add_parser(
        "convert_f90", description=convert_f90_description, help=convert_f90_description
    )
    setup_convert_f90_parser(convert_f90_parser)
    convert_f90_parser.set_defaults(func=convert_f90_main)
    # ============================================================================
    # PARSE COMMANDS AND EXECUTE THE CORRECT FUNCTION
    # ============================================================================
    args = parser.parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
