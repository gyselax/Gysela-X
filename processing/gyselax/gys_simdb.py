"""
Command-line interface for Gysela-X SimDB tools.
"""
import argparse
import sys
import os

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
simdb_dir = os.path.join(current_dir, "../../simdb")
simdb_abs_dir = os.path.abspath(simdb_dir)
sys.path.append(simdb_abs_dir)

from create_manifest import create_manifest  # pylint: disable=wrong-import-position

def main():
    """main entry point for gys-simdb command."""
    parser = argparse.ArgumentParser(description="Gysela-X SimDB tools")
    subparsers = parser.add_subparsers(dest="command", title="Available commands", required=True)

    #add sub-command create-manifest
    manifest_parser = subparsers.add_parser(
        "create-manifest",
        description="Create a manifest file for a Gysela-X run",
        help="Create a manifest file for a Gysela-X run",
    )

    # add arguments of create_manifest.py
    # User prompt entry (or not)
    manifest_parser.add_argument('-u', '--userPrompt', nargs='?', type=str, const='True', default='False', help='Use user prompt or command line. True for user prompt, False for command line')
    # Simulation directory (containing Gysela_info.out and output files)
    manifest_parser.add_argument('-s', '--runDir', nargs='?', type=str, default=None, help='Give the path to the simulation directory (containing Gysela_info.out and output files)')
    # init yaml file
    manifest_parser.add_argument('-i', '--initFile', nargs='?', type=str, default=None, help='Give the path to the init_*.yaml file')
    # run yaml file
    manifest_parser.add_argument('-r', '--runFile', nargs='?', type=str, default=None, help='Give the path to the run_*.yaml file')
    # pdi yaml file
    manifest_parser.add_argument('-p', '--pdiFile', nargs='?', type=str, default=None, help='Give the path to the pdi_*.yaml file')
    # Get alias
    manifest_parser.add_argument('-a', '--alias', nargs='?', type=str, default='test', help='Name of the gysela-x run')
    # user comment
    manifest_parser.add_argument('-uc', '--userComment', nargs='?', type=str, default='No comment', help='User comment on this simulation')

    # Associate the function create_manifest with this sub-command
    manifest_parser.set_defaults(func=lambda args: create_manifest(
        run_dir=args.runDir,
        init_file=args.initFile,
        run_file=args.runFile,
        pdi_file=args.pdiFile,
        alias=args.alias,
        user_comment=args.userComment,
        user_prompt=(args.userPrompt == 'True')
    ))

    # Parse the arguments and execute the associated function
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
    
