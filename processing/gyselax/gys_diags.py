"""
Command-line interface for Gysela-X diagnostics python tools.

============================================================================
ADD NEW COMMANDS HERE
============================================================================
To add a new diagnostics subcommand:
1. Create a new parser: new_parser = subparsers.add_parser("command_name", ...)
2. Add arguments: new_parser.set_default(func="function to be executed")

Example commands that could be added:
  - diagnostics: Diagnostic tools and analysis (see "extract_slice" command beneath as example)
  - analysis: Post-processing analysis
  - plot: Visualisation tools
============================================================================
"""

import argparse
from argparse import ArgumentParser

from gyselax.common import run
from gyselax.diagnostics.compare_slice import (
    main as compare_main,
)
from gyselax.diagnostics.compare_slice import (
    setup_compare_slice_parser,
)
from gyselax.diagnostics.conservation import (
    main as conservation_main,
)
from gyselax.diagnostics.conservation import (
    setup_conservation_parser,
)
from gyselax.diagnostics.conservation_2d import (
    main as conservation_2d_main,
)
from gyselax.diagnostics.conservation_2d import (
    setup_conservation_2d_parser,
)
from gyselax.diagnostics.extract_slice import (
    main as extract_main,
)
from gyselax.diagnostics.extract_slice import (
    setup_extract_slice_parser,
)
from gyselax.diagnostics.GAM_dynamics import (
    main as GAM_dynamics_main,
)
from gyselax.diagnostics.GAM_dynamics import (
    setup_GAM_dynamics_parser,
)
from gyselax.utils.compare_f90 import (
    main as compare_f90_main,
)
from gyselax.utils.compare_f90 import (
    setup_compare_f90_parser,
)


def main():
    parser = ArgumentParser(description="Gysela-X diagnostics tools", formatter_class=argparse.RawTextHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract_slice", help="Extract slices", formatter_class=argparse.RawTextHelpFormatter
    )
    setup_extract_slice_parser(extract_parser)
    extract_parser.set_defaults(func=extract_main)

    compare_parser = subparsers.add_parser(
        "compare_slice", help="Compare slices", formatter_class=argparse.RawTextHelpFormatter
    )
    setup_compare_slice_parser(compare_parser)
    compare_parser.set_defaults(func=compare_main)

    compare_f90_parser = subparsers.add_parser(
        "compare_f90", help="Compares Gysela Fortran results", formatter_class=argparse.RawTextHelpFormatter
    )
    setup_compare_f90_parser(compare_f90_parser)
    compare_f90_parser.set_defaults(func=compare_f90_main)

    GAM_dynamics_parser = subparsers.add_parser(
        "GAM_dynamics",
        help="GAM Dynamics",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_GAM_dynamics_parser(GAM_dynamics_parser)
    GAM_dynamics_parser.set_defaults(func=GAM_dynamics_main)

    conservation_parser = subparsers.add_parser(
        "conservation",
        help="Conservation laws diagnostics in 2D poloidal plane (R,Z)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_conservation_parser(conservation_parser)
    conservation_parser.set_defaults(func=conservation_main)

    conservation_2d_parser = subparsers.add_parser(
        "conservation_2d",
        help="Conservation laws diagnostics in 2D poloidal plane (R,Z)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    setup_conservation_2d_parser(conservation_2d_parser)
    conservation_2d_parser.set_defaults(func=conservation_2d_main)

    run(parser)


if __name__ == "__main__":
    main()
