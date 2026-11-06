#!/bin/bash
#SBATCH --account=dci
#SBATCH --job-name="gys"
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=%A.out
#SBATCH --time=00:30:00
#SBATCH --gpu-srange=800-1700

set -eu

# srun -- /opt/rocm-6.2.1/bin/rocm-smi -r

source environment.sh

# export GX_ARCH=<MACHINE>
# source bin/load_environment.sh
# cd wk
# python subgys.py ../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir D_RH_INIT --init=init_tokamaxi_RH_small.yaml
# ```

cd -- "${CASE_RESULT_DIRECTORY}"

export BINDING_VARIANT="Adastra_MI250_8TasksWith8ThreadsAnd1GPU"
srun --ntasks-per-node=8 --cpu-bind=none --mem-bind=none --label \
    -- embind "${CASE_INTEGRATOR_BINARY}" "${CASE_INTEGRATOR_CONFIGURATION}" "${CASE_DIAGNOSTICS_CONFIGURATION}"
