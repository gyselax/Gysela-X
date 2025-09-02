"""
Field Diagnostic examples.
"""
import argparse
from Field import Field # pylint: disable=import-error

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Field Diagnostic examples")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default='GyselaX_io.nc',
                        type=str,
                        required=False,
                        help='NetCDF file containing the simulation results (default:GyselaX_io.nc)')
    parser.add_argument('-s','--select',
                        action='store',
                        nargs='?',
                        default='',
                        type=str,
                        help="Position of the slice to extract (default: '')")
    parser.add_argument("--cartesian",
                        action="store_true",
                        help = "Whether the generated slice should be in cartesian coordinates (if at all possible)")
    args = parser.parse_args()

    print('\n---- Field Diagnostic - Tor 2 ----')
    field_tor2 = Field(args.input_file)
    field_tor2.plot_slice('fdistribu_sptor2Dv2D', str_select=args.select, cartesian_coords = args.cartesian)
    Field.plot_poloidalCS(field_tor2)
    Field.compare_slice("species=0,timestep1=0,timestep2=2", args.input_file)
