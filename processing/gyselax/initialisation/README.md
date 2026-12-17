# Gysela-X++ Initialisation

This folder contains Python scripts to generate the input file (HDF5 or NetCDF) for Gysela-X++ initialisation, i.e., containing: the mesh, the magnetic configuration and the initial distribution function.

## Files Overview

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

## Distribution function files

The distribution function is saved as one file per MPI process of the simulation,
`fdistribu/GyselaX_fdistribu_d00000_r<rank>.nc`, each file holding the block of data read by that rank.
**The number of files, `-n`, must be the number of MPI processes the simulation will run with.**

```bash
gys-init -i <YAMLinputFileName> -o <output_folder> -n <simulation_mpi_processes>
```

`gys-init` then launches itself on `-n` MPI processes, which compute and write the files in parallel:

- inside a SLURM allocation (`salloc` or a batch job), with `srun`, spread over all the nodes of the
  allocation (`-N/--nodes` to use fewer), each process using all the cores left to it;
- on a local computer, with `mpiexec` when it and `mpi4py` are available (e.g. from the spack environment);
- otherwise, a single process writes all the files, which is slower but gives the same files.

The `--> Launching:` line shows the command used. Without `-n`, the number of files is `SLURM_NTASKS`
inside a SLURM job, and 1 otherwise.

Writing is limited by the computation of the Maxwellian when each process has few cores, and by
the file system otherwise. The defaults give each process all its cores, which is the fastest setting;
`-t` sets the number of threads per process explicitly. The memory needed is about 1 GB per process.

`gys-init` can also be launched with MPI directly (`srun -n 64 gys-init ...`); it then writes the
files without launching other processes. `--serial` writes all the files from the current process.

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

## References

- [gysmc package](https://github.com/gyselax/gysela_magnet_conf/tree/main)
- [GVEC Documentation](https://gvec.readthedocs.io/latest/)
- [Culham Equilibrium](https://gitlab.maisondelasimulation.fr/gysela-developpers/gysela/-/blob/kobrejan_external_collisions/doc/GYSELA_Culham/GYSELA_Culham.pdf)
- [Gyselalib++ Documentation](https://gyselax.github.io/gyselalibxx/)
