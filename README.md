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

## Sourcing the environment

```bash
source gyselalibxx/toolchains/<MACHINE>/environment.sh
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
python -m venv py_gyselax_env
source py_gyselax_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -e processing/
mkdir simdir
cd simdir
gys-init -i ../processing/gyselax/initialisation/input_examples/init_TokamAxi_RH_small.yaml -f NetCDF -o . -p
../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi ../simulations/Gysela-TokamAxi/RH/run_TokamAxi_RH_small.yaml ../simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml
```

### Gysela-Stellarator

```bash
python -m venv py_gyselax_env
source py_gyselax_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -e processing/
mkdir simdir
cd simdir
gys-init -i ../processing/gyselax/initialisation/input_examples/init_EllipStell_lowres.yaml -f NetCDF -o . -p
../build/simulations/Gysela-Stellarator/Gysela-Stellarator ../simulations/Gysela-Stellarator/run_Stellarator_default.yaml ../simulations/Gysela-Stellarator/pdi_stellarator.yaml
```

For more details see [simulations/Gysela-Stellarator/README.md](simulations/Gysela-Stellarator/README.md).

## Script Submission

To submit a simulation using the `subgys.py` script, you must activate the Spack environment, activate your Python virtual environment, and explicitly add PDI to your Python path.

### First-Time Setup

If you have not yet created your Python virtual environment, run these steps once:

```bash
source <path/to/environment.sh>
python -m venv py_gyselax_env
source py_gyselax_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -e processing/
```

### Submitting a Job

Every time you log in to Adastra to run a simulation, you must source your environments and the PDI path script before submitting:

```bash
# 1. Activate environments
source <path/to/environment.sh>
source py_gyselax_env/bin/activate

cd wk

# 2. Add PDI to your PYTHONPATH (Must be sourced!)
source set_pdi_pythonpath.sh

# 3. Launch the simulation using the subgys.py submission script
python subgys.py ../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir D_RH_INIT --init=init_tokamaxi_RH_small.yaml
```

***
[^GYSELA]: <https://gyselax.github.io/>

[^gyselalibxx]: <https://github.com/gyselax/gyselalibxx>
