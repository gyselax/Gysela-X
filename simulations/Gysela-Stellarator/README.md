# Gysela-Stellarator

5D gyrokinetic simulation for stellarator geometry.

## Files

| File | Description |
| ------ | ------------- |
| `gysela_stellarator.cpp` | Main simulation source (mesh init, magnetic config, splines, Vlasov solver) |
| `pdi_stellarator.yaml` | PDI configuration for NetCDF I/O (variable names, dimensions, read/write events) |
| `run_Stellarator_default.yaml` | Runtime parameters (timestep, iterations, output frequency, file paths) |
| `CMakeLists.txt` | Build target and library dependencies |

## Prerequisites

1. **Build the simulation** (from the `build/` directory):

   ```bash
   cmake --build . --target Gysela-Stellarator -j<nproc>
   ```

   where `<nproc>` specifies the number of processors used for the build

2. **Generate the initial configuration** using `gys-init` with a stellarator input YAML:

   ```bash
   gys-init -i <path_to>/init_EllipStell_lowres.yaml -f NetCDF -o . -p
   ```

   Input examples are located in:

   ```none
   processing/gyselax/initialisation/input_examples/
   ```

   The stellarator case requires two files:

   - `init_EllipStell_lowres.yaml` — mesh, species, and geometry settings (references the `.ini` file via `gvec_file`)
   - `geometry_EllipStell_lowres.ini` — GVEC parameter file (boundary shape, iota/pressure profiles, resolution)

   This produces `GyselaX_initconfig.nc` containing the 3D magnetic configuration (R, Z, B_norm, B_contra, safety factor, pressure, species info).

## Running the Simulation

```bash
mpirun -p <nproc> ./Gysela-Stellarator run_Stellarator_default.yaml pdi_stellarator.yaml
```

where `<nproc>` specifies the number of processors used for the execution.

## Magnetic Configuration Pipeline

The 3D equilibrium is computed by the [GVEC](https://gvec.readthedocs.io/) library via the `gysmc` Python package:

```none
geometry_EllipStell_lowres.ini
        │
        ▼
  gys-init (Python)
  └── GvecMagnetConfig.from_params(gvec_file)
      ├── GVEC solves 3D MHD equilibrium
      └── .to_gyselaX(tor1, tor2, tor3) → writes NetCDF
        │
        ▼
  GyselaX_initconfig.nc
        │
        ▼
  Gysela-Stellarator (C++)
  └── reads via PDI: R_coord, Z_coord, B_norm, B_contra, safety_factor, ...
```
