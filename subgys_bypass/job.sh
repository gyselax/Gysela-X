#!/bin/bash
#SBATCH --account=dci
#SBATCH --job-name="gys"
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=%A.out
#SBATCH --time=01:00:00
#SBATCH --gpu-srange=800-1700

set -eu -o pipefail

srun -- /opt/rocm-6.2.1/bin/rocm-smi -r

################################################################################
# Case setup

source environment.sh

cd -- "${CASE_RESULT_DIRECTORY}"

echo "Results directory:        '${CASE_RESULT_DIRECTORY}'"
echo "Integrator binary:        '${CASE_INTEGRATOR_BINARY}'"
echo "Integrator configuration: '${CASE_INTEGRATOR_CONFIGURATION}'"
echo "Diagnostic configuration: '${CASE_DIAGNOSTICS_CONFIGURATION}'"

cp --no-clobber -- "${CASE_INTEGRATOR_BINARY}" "integrator"
cp --no-clobber -- "${CASE_INTEGRATOR_CONFIGURATION}" "integrator.yaml"
cp --no-clobber -- "${CASE_DIAGNOSTICS_CONFIGURATION}" "diagnostics.yaml"

{
    export -p
    export -f
} &>"${SLURM_JOB_ID}.environ" # env
scontrol show hostnames &>"${SLURM_JOB_ID}.nodes"
ldd -- "${CASE_INTEGRATOR_BINARY}" >"${SLURM_JOB_ID}.ldd"
sha256sum -- \
    integrator integrator.yaml diagnostics.yaml \
    "$(realpath -- "${CASE_INTEGRATOR_BINARY}")" \
    "$(realpath -- "${CASE_INTEGRATOR_CONFIGURATION}")" \
    "$(realpath -- "${CASE_DIAGNOSTICS_CONFIGURATION}")" >"${SLURM_JOB_ID}.hash"

function Restart() {
    # 1=dataset.[nc|h5] 2=key
    function GetDatasetValue() { python3 -c "import xarray as x,sys; print(x.open_dataset(sys.argv[1])[sys.argv[2]].values.item())" "${1}" "${2}"; }
    # 1=run config.yaml 2=key
    function GetConfigurationValue() { sed -n "s/^ *${2}: *\([^ #]*\).*/\1/p" "${1}"; }
    shopt -s nullglob
    local LATEST_RESTART_FILE="$(for RESTART_FILE in GyselaX_fdistribu_d*.{nc,h5}; do
        echo "$(GetDatasetValue "${RESTART_FILE}" "time_fdistribu") $(basename -- "${RESTART_FILE}")"
    done | sort -g | tail -1 | cut -d' ' -f2-)"
    shopt -u nullglob
    if [[ "${LATEST_RESTART_FILE}" == "" ]]; then
        echo "No (initial) restart found, you have to initialize the simulation first."
        exit 1
    fi
    local LATEST_RESTART_INDEX="$(GetDatasetValue "${LATEST_RESTART_FILE}" "id_run")"
    local MAXIMUM_RESTART="$(GetConfigurationValue "integrator.yaml" "max_runs")"
    if ((!(LATEST_RESTART_INDEX < MAXIMUM_RESTART))); then
        echo "All restart have been done, not scheduling another run."
        return 1
    fi
    sed -i "s|^\( *fdistribu_filename:\).*|\1 ${LATEST_RESTART_FILE}|" "integrator.yaml"
    echo "################################################################################"
    echo "# RESTART"
    echo "# (Re-)Starting the integrator with simulation state: ${LATEST_RESTART_FILE}"
    echo "################################################################################"
}

################################################################################
# Binding, MPI/OpenMP and scalability tuning

export BINDING_VARIANT="Adastra_MI250_8TasksWith8ThreadsAnd1GPU"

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

while Restart; do
    srun --ntasks-per-node=8 --cpu-bind=none --mem-bind=none --label \
        -- "${SLURM_SUBMIT_DIR}/embind" \
        "./integrator" "integrator.yaml" "diagnostics.yaml"
done |& tee "${SLURM_JOB_ID}.log"
