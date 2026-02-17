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

from argparse import ArgumentParser

from gyselax.diagnostics.extract_slice import (
    setup_extract_slice_parser,
    main as extract_main,
)
from gyselax.diagnostics.compare_slice import (
    setup_compare_slice_parser,
    main as compare_main,
)
from gyselax.diagnostics.conservation import (
    setup_conservation_parser,
    main as conservation_main,
)
from gyselax.diagnostics.conservation_2d import (
    setup_conservation_2d_parser,
    main as conservation_2d_main,
)

from gyselax.common import run


def main():
    parser = ArgumentParser(description="Gysela-X diagnostics tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract_slice", help="Extract slices")
    setup_extract_slice_parser(extract_parser)
    extract_parser.set_defaults(func=extract_main)

    compare_parser = subparsers.add_parser("compare_slice", help="Compare slices")
    setup_compare_slice_parser(compare_parser)
    compare_parser.set_defaults(func=compare_main)

    conservation_parser = subparsers.add_parser("conservation", help="Conservation laws diagnostics")
    setup_conservation_parser(conservation_parser)
    conservation_parser.set_defaults(func=conservation_main)

    conservation_2d_parser = subparsers.add_parser("conservation_2d", help="Conservation laws diagnostics in 2D poloidal plane (R,Z)")
    setup_conservation_2d_parser(conservation_2d_parser)
    conservation_2d_parser.set_defaults(func=conservation_2d_main)

    run(parser)


if __name__ == "__main__":
    main()
