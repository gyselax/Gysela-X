"""
Field Diagnostic tests.
"""

import argparse
import time
import tracemalloc

from gyselax.diagnostics.Field import Field


def setup_test_parser(parser):
    parser.add_argument(
        "--i",
        action="store",
        required=True,
        help="Path to the GyselaX I/O file.",
    )
    parser.add_argument(
        "--a",
        action="store_true",
        help="Whether to launch all tests or just the first specific.",
    )
    parser.add_argument(
        "--interp",
        action="store",
        type=str,
        default="spline16",
        required=False,
        help="Interpolation Method to use (none, bicubic, spline16, spline36, gaussian, quadratic,...).",
    )


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(description="Field Diagnostic test.")
        setup_test_parser(parser)
        args = parser.parse_args()

    tracemalloc.start()
    t0 = time.perf_counter()
    diag = Field(args.i)
    t1 = time.perf_counter()
    diag.plot_slice(
        "fdistribu", str_select="species=0,vpar=0,mu=0.19", cartesian_coords=True, interpolation=args.interp
    )
    t2 = time.perf_counter()
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"[PERF] Initialisation time : {t1 - t0:.3f} s")
    print(f"[PERF] Rendering time     : {t2 - t1:.3f} s")
    print(f"[PERF] Total elapsed time : {t2 - t0:.3f} s")
    print(f"[PERF] Peak memory usage: {peak / 1024**2:.2f} MiB")

    if args.a:
        diag.plot_slice(
            "fdistribu",
            str_select="time=1,species=0,vpar=0,mu=0,tor1=0.5555",
            cartesian_coords=True,
            interpolation=args.interp,
        )
        diag.plot_slice(
            "fdistribu", str_select="time=1,species=0,vpar=0,mu=0.19", cartesian_coords=True, interpolation=args.interp
        )
        diag.plot_slice(
            "fdistribu",
            str_select="species=0,vpar=0,mu=0,tor1=0.5,tor2=0",
            cartesian_coords=True,
            interpolation=args.interp,
        )
        diag.plot_slice(
            "fdistribu",
            str_select="species=0,vpar=0.753,mu=0,tor1=0.5",
            cartesian_coords=True,
            interpolation=args.interp,
        )
        diag.plot_slice(
            "fdistribu", str_select="species=0,tor1=0,tor2=0.0", cartesian_coords=False, interpolation=args.interp
        )
        diag.plot_slice(
            "fdistribu", str_select="species=0,vpar=0.753,mu=0.19", cartesian_coords=True, interpolation=args.interp
        )
        diag.plot_slice(
            "electrostatic_potential", str_select="time=-1,vpar=0", cartesian_coords=False, interpolation=args.interp
        )
        diag.plot_slice(
            "electrostatic_potential", str_select="time=1.5,vpar=0", cartesian_coords=False, interpolation=args.interp
        )
        diag.plot_slice(
            "electrostatic_potential", str_select="tor1=0", cartesian_coords=False, interpolation=args.interp
        )
        diag.plot_slice("electrostatic_potential", str_select="", cartesian_coords=False, interpolation=args.interp)
        diag.plot_poloidalCS(interpolation=args.interp)


if __name__ == "__main__":

    main()
