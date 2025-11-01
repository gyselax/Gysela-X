"""
Field Diagnostic tests.
"""

import argparse
import time
import tracemalloc
from Field import Field  # pylint: disable=import-error

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Field Diagnostic test.")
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

    args = parser.parse_args()
    diag = Field(args.i)
    print("\n")
    print("-------- Diagnostic's Content (__repr__) --------")
    print(diag)
    print("\n")

    tracemalloc.start()
    t0 = time.perf_counter()

    f = diag.fdistribu_sptor2Dv2D

    t1 = time.perf_counter()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"  elapsed: {t1 - t0:.3f} s")
    print(f"  peak memory: {peak / 1024**2:.2f} MiB")
    print(f"  fdistribu's content :\n{f}")

    diag.export_dataset("fdistribu_sptor2Dv2D", "timestep=1,species=0,vpar=0,mu=0.1111", "fdistribu_export.nc")

    if args.a:
        diag.plot_slice(
            "fdistribu_sptor2Dv2D", str_select="timestep=1,species=0,vpar=0,mu=0,tor1=0.5555", cartesian_coords=True
        )
        diag.plot_slice(
            "fdistribu_sptor2Dv2D", str_select="timestep=1,species=0,vpar=0,mu=0.1111", cartesian_coords=True
        )

        diag.plot_slice(
            "fdistribu_sptor2Dv2D", str_select="species=0,vpar=0,mu=0,tor1=0.5,tor2=0", cartesian_coords=True
        )
        diag.plot_slice("fdistribu_sptor2Dv2D", str_select="species=0,vpar=0.753,mu=0,tor1=0.5", cartesian_coords=True)
        diag.plot_slice("fdistribu_sptor2Dv2D", str_select="species=0,tor1=0,tor2=0.0", cartesian_coords=False)
        diag.plot_slice("fdistribu_sptor2Dv2D", str_select="species=0,vpar=0.753,mu=0", cartesian_coords=True)

        diag.plot_slice("electrostatic_potential_tor2D", str_select="timestep=-1,vpar=0", cartesian_coords=False)
        diag.plot_slice("electrostatic_potential_tor2D", str_select="timestep=1.5,vpar=0", cartesian_coords=False)
        diag.plot_slice("electrostatic_potential_tor2D", str_select="tor1=0", cartesian_coords=False)
        diag.plot_slice("electrostatic_potential_tor2D", str_select="", cartesian_coords=False)
        diag.plot_poloidalCS()
