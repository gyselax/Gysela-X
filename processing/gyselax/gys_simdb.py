"""
Command-line interface for Gysela-X SimDB tools.
"""
from argparse import ArgumentParser

from gyselax.common import run
from gyselax.simdb.simdb_parser import setup_simdb_parser


def main():
    parser = ArgumentParser(description="Gysela-X SimDB tools")
    setup_simdb_parser(parser)
    run(parser)

if __name__ == "__main__":
    main()
