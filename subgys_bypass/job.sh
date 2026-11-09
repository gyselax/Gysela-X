#!/bin/bash
#SBATCH --account=dci
#SBATCH --job-name="gys"
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=%A.out
#SBATCH --time=01:00:00
#SBATCH --gpu-srange=800-1700

set -eu

srun -- /opt/rocm-6.2.1/bin/rocm-smi -r

source environment.sh
BINDING_SCRIPT="${PWD}/embind"

cd -- "${CASE_RESULT_DIRECTORY}"

export KOLIOP_DEBUG_PrepareBlockPosition=""
export KOLIOP_DEBUG_koliop_Create=""

export MPICH_GPU_SUPPORT_ENABLED="1"
# export MPICH_ALLTOALL_SYNC_FREQ="2"
export MPICH_OFI_CXI_COUNTER_REPORT="2"

# NOTE: Ensure tmp directories are scalable and not in the home.
srun --ntasks-per-node=1 --label -- bash -c '
set -eu
NODE_LOCAL="/tmp/${USER}/${SLURM_JOB_ID}"
export TMPDIR="${NODE_LOCAL}/tmp"
export XDG_CACHE_HOME="${NODE_LOCAL}/cache"
export XDG_CONFIG_HOME="${NODE_LOCAL}/config"
export ROCFFT_RTC_CACHE_PATH="${NODE_LOCAL}/rocfft_rtc_cache.db"
export AMD_COMGR_CACHE_DIR="${NODE_LOCAL}/comgr"
export MIOPEN_USER_DB_PATH="${NODE_LOCAL}/miopen"
export MIOPEN_CUSTOM_CACHE_DIR="${NODE_LOCAL}/miopen_cache"
mkdir -p "${NODE_LOCAL}" "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" \
         "${ROCFFT_RTC_CACHE_PATH}" "${AMD_COMGR_CACHE_DIR}" "${MIOPEN_USER_DB_PATH}" \
         "${MIOPEN_CUSTOM_CACHE_DIR}"
'

{
    export -p
    export -f
} &>"${SLURM_JOB_ID}.environ" # env
scontrol show hostnames &>"${SLURM_JOB_ID}.nodes"
ldd -- "${CASE_INTEGRATOR_BINARY}" >"${SLURM_JOB_ID}.ldd"
sha256sum -- "$(realpath -- ${CASE_INTEGRATOR_BINARY})" \
    "$(realpath -- ${CASE_INTEGRATOR_CONFIGURATION})" \
    "$(realpath -- ${CASE_DIAGNOSTICS_CONFIGURATION})" >"${SLURM_JOB_ID}.hash"

echo "Integrator binary:        '${CASE_INTEGRATOR_BINARY}'"
echo "Integrator configuration: '${CASE_INTEGRATOR_CONFIGURATION}'"
echo "Diagnostic configuration: '${CASE_DIAGNOSTICS_CONFIGURATION}'"
echo "Results directory:        '${CASE_RESULT_DIRECTORY}'"

export BINDING_VARIANT="Adastra_MI250_8TasksWith8ThreadsAnd1GPU"
srun --ntasks-per-node=8 --cpu-bind=none --mem-bind=none --label \
    -- "${BINDING_SCRIPT}" \
    "${CASE_INTEGRATOR_BINARY}" "${CASE_INTEGRATOR_CONFIGURATION}" "${CASE_DIAGNOSTICS_CONFIGURATION}" |& tee "${SLURM_JOB_ID}.log"
