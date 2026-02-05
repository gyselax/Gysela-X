# Gysela-X++ Initialisation

This folder contains Python scripts to generate the input file (HDF5 or NetCDF) for Gysela-X++ initialisation, i.e., containing: the mesh, the magnetic configuration and the initial distribution function.

## Files Overview

- `func_culham_equilibrium.py`: All functions to define a Culham equilibrium
- `init_culham_magnetconfig.py`: All functions to initialise the magnetic configuration (grid, breakpoints, geometry and magnetic field, ...) and generate the Xarray Dataset associated
- `init_distribution_function.py`: All functions to initialise the distribution function as a Maxwellian and generate the Xarray Dataset associated
- `gyselaX_init.py`: The main program that calls both the initialisation of the magnetic configuration and of the distribution function

## Basic Usage

To see all available options use:

```bash
python gyselaX_init.py --help
```

Using:

```bash
python gyselaX_init.py
```

is equivalent to:

```bash
python gyselaX_init.py -i input_examples/input_paramsTokamAxi_culham.yaml
```

or

```bash
python gyselaX_init.py -i input_examples/input_paramsTokamAxi_culham.yaml -o GyselaX_TokamAxi_00000.nc
```

## Output Formats

By default, the results are saved in NetCDF format. If you want to save the results in HDF5 format, you have to specify an '.h5' extension for the output file name:

```bash
python gyselaX_init.py -i <YAMLinputFileName> -o GyselaX_TokamAxi_00000.h5
```

## Visualisation

You can activate the generation of figures by adding the option "-p" when calling `gyselaX_init.py`:

```bash
python gyselaX_init.py -i <YAMLinputFileName> -o GyselaX_TokamAxi_00000.h5 -p
```

## Geometry Options

The script `gyselaX_init.py` is generic for 2D axi-symmetric geometry or 3D tokamak geometry. You can choose between different geometry solvers:

### Culham Geometry (Default)

For the Tokamak geometry, you can use the dedicated input file:

```bash
python gyselaX_init.py -i input_examples/input_params_forTokamak.yaml -o GyselaX_Tokamak_00000.nc -p
```

### GVEC Geometry

The GVEC integration provides an alternative to the Culham equilibrium model for computing tokamak geometry.

#### Prerequisites

1. **GVEC Python package**: Install the GVEC Python interface
   ```bash
   pip install gvec
   ```

2. **GVEC Fortran library**: Ensure the GVEC Fortran library is compiled and available

#### Usage

The main initialisation script supports a `--geometry` option:

```bash
# Use Culham geometry (default)
python gyselaX_init.py -i input_examples/input_paramsTokamAxi_culham.yaml -g culham

# Use GVEC geometry
python gyselaX_init.py -i input_examples/input_paramsTokamAxi_culham.yaml -g gvec
```

#### Programmatic Usage

```python
import init_culham_magnetconfig as init_magnetconfig

# Force GVEC usage
init_magnetconfig.GVEC_AVAILABLE = True

# Or force Culham usage
init_magnetconfig.GVEC_AVAILABLE = False

# Initialise magnetic configuration
[ds_mesh, ds_species_info, ds_profiles, ds_geometry, ds_magnetfield] = \
    init_magnetconfig.init_culham_magnetconfig(input_yaml_file)
```

#### GVEC Features

- **Automatic fallback**: If GVEC is not available, the system automatically falls back to the Culham geometry
- **Command-line control**: Choose between Culham and GVEC geometry via command-line argument
- **Compatible output**: GVEC geometry produces the same xarray Dataset structure as Culham geometry

#### Debug Mode

Enable debug output by setting environment variables:

```bash
export GVEC_DEBUG=1
export GVEC_VERBOSE=1
```

## References

- [GVEC Documentation](https://gvec.readthedocs.io/latest/)
- [Culham Equilibrium](https://gitlab.maisondelasimulation.fr/gysela-developpers/gysela/-/blob/kobrejan_external_collisions/doc/GYSELA_Culham/GYSELA_Culham.pdf)
- [Gyselalib++ Documentation](https://gyselax.github.io/gyselalibxx/)