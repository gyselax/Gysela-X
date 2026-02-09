from argparse import ArgumentParser


def run(parser: ArgumentParser):
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
