"""
Command-line interface for Gysela-X initialisation python tools.

============================================================================
ADD NEW COMMANDS HERE
============================================================================
To add a new initialisation subcommand:
1. Create a new parser: new_parser = subparsers.add_parser("command_name", ...)
2. Add arguments: new_parser.set_default(func="function to be executed")

Example commands that could be added:
  - initialisation: Initialisation tools (see "init" command beneath as example)
============================================================================
"""

from argparse import ArgumentParser

from gyselax.common import run
from gyselax.initialisation.gyselaX_init import main as init_main
from gyselax.initialisation.gyselaX_init import setup_init_parser


def main():
    parser = ArgumentParser(description="Gysela-X initialisation tools")
    setup_init_parser(parser)
    parser.set_defaults(func=init_main)
    run(parser)


if __name__ == "__main__":
    main()
