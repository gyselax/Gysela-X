# Gysela-X++

This repository will contain all semi-Lagrangian kinetic simulations for plasma turbulence. The idea is to extend the capabilities of the GYSELA code [^GYSELA] to exascale architecture and more physics.
The simulations are built using the gyselalibxx library [^gyselalibxx]. The objective is to built a framework for exascale simulations that will contain:

- Gysela-TokamAxi
- Gysela-Tokamak
- Gysela-Stellarator

## Installing

```bash
git clone git@gitlab.maisondelasimulation.fr:gysela-developpers/Gysela-X.git
cd Gysela-X
./bin/submodules_sync
```

## Setting up the environment

```bash
export GX_ARCH=<MACHINE>
source bin/load_environment.sh
```

For more details see [Gyselalib++ environment toolchains](https://gyselax.github.io/gyselalibxx/toolchains/index.html#environment-setup).

## Building

```bash
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=gyselalibxx/toolchains/<MACHINE>/toolchain.cmake
cmake --build build -j 4
```

or for personal PC

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON 
cmake --build build-cpu
ln -s build-cpu/compile_commands.json compile_commands.json
cd build-cpu
ctest
```

## Building only documentation

```bash
cmake -DGYSELAX_COMPILE_SOURCE=OFF -DGYSELAX_BUILD_DOCUMENTATION=ON -B build-docs .
cmake --build build-docs
firefox build-docs/docs/html/index.html
```

## Running Manually

### Gysela-TokamAxi

```bash
mkdir simdir
cd simdir
gys-init -i ../processing/gyselax/initialisation/input_examples/init_TokamAxi_RH_small.yaml -f NetCDF -o . -p
../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi ../simulations/Gysela-TokamAxi/RH/run_TokamAxi_RH_small.yaml ../simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml
```

### Gysela-Stellarator

```bash
mkdir simdir
cd simdir
gys-init -i ../processing/gyselax/initialisation/input_examples/init_EllipStell_lowres.yaml -f NetCDF -o . -p
../build/simulations/Gysela-Stellarator/Gysela-Stellarator ../simulations/Gysela-Stellarator/run_Stellarator_default.yaml ../simulations/Gysela-Stellarator/pdi_stellarator.yaml
```

For more details see [simulations/Gysela-Stellarator/README.md](simulations/Gysela-Stellarator/README.md).

## Script Submission

To submit a simulation using the `subgys.py` script, you must activate the Spack environment, activate your Python virtual environment, and explicitly add PDI to your Python path.

Every time you log in to Adastra to run a simulation, you must export your architecture and source `load_environment.sh` before submitting:

```bash
# 1. Activate environments
export GX_ARCH=<MACHINE>
source bin/load_environment.sh

cd wk

# 2. Launch the simulation using the subgys.py submission script
python subgys.py ../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir D_RH_INIT --init=init_tokamaxi_RH_small.yaml
```

## SimDB Integration

Gysela-X includes tools for generating **manifest files** that can be ingested into **SimDB**. These manifests describe the inputs, outputs, and metadata of Gysela-X simulation runs, enabling better tracking and management of simulation data.

### Generating Manifests
```bash
gys-simdb create-manifest \
  -u False \
  -s /path/to/simulation_directory \
  -i /path/to/init_*.yaml \
  -r /path/to/run_*.yaml \
  -p /path/to/pdi_*.yaml \
  -a simulation_alias \
  -uc "Your comment about the simulation"
```

This will create a YAML file named `manifest_<alias>.yaml` in the current directory. This file can then be ingested into **SimDB** to track and manage your simulation data.

For more details, see:
- [SimDB Tools Documentation](simdb/README.md) - How to use `gys-simdb` and generate manifests.

***
[^GYSELA]: <https://gyselax.github.io/>

[^gyselalibxx]: <https://github.com/gyselax/gyselalibxx>
