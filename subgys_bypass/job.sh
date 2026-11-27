#!/bin/bash
#SBATCH --account=dci
#SBATCH --job-name="gys"
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=%A.out
#SBATCH --time=06:00:00
#SBATCH --gpu-srange=800-1700

set -eu -o pipefail

srun -- /opt/rocm-6.2.1/bin/rocm-smi -r >/dev/null

################################################################################
# Case setup

source environment.sh

# Only one job at a time per result directory. The lock is released automatically when the job ends.
exec 9>>"${CASE_RESULT_DIRECTORY}/gyselax.lock"
if ! flock --nonblock 9; then
    echo "[ERROR] Job $(cat -- "${CASE_RESULT_DIRECTORY}/gyselax.lock") is already running in '${CASE_RESULT_DIRECTORY}', exiting." >&2
    exit 1
fi
echo "[INFO] Taking ownership of '${CASE_RESULT_DIRECTORY}'."
: >"${CASE_RESULT_DIRECTORY}/gyselax.lock"
echo "${SLURM_JOB_ID}" >&9

cd -- "${CASE_RESULT_DIRECTORY}"

if [ ! -f "GyselaX_initconfig.nc" ]; then
    echo "[INFO] Initializing for: '${CASE_INITIALIZATION_CONFIGURATION}' in '${CASE_RESULT_DIRECTORY}'"
    gys-init \
        --input_file "${CASE_INITIALIZATION_CONFIGURATION}" \
        --format_files NetCDF \
        --output_folder "${CASE_RESULT_DIRECTORY}" \
        --plots \
        --nprocs "$((SLURM_NNODES * 8))" \
        --nodes "$((SLURM_NNODES))"
else
    echo "[INFO] Already initialized."
fi

echo "[INFO] Results directory:        '${CASE_RESULT_DIRECTORY}'"
echo "[INFO] Integrator binary:        '${CASE_INTEGRATOR_BINARY}'"
echo "[INFO] Integrator configuration: '${CASE_INTEGRATOR_CONFIGURATION}'"
echo "[INFO] Diagnostic configuration: '${CASE_DIAGNOSTICS_CONFIGURATION}'"

cp -- "${CASE_INTEGRATOR_BINARY}" "integrator"
cp -- "${CASE_INTEGRATOR_CONFIGURATION}" "integrator.yaml"
cp -- "${CASE_DIAGNOSTICS_CONFIGURATION}" "diagnostics.yaml"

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
    function GetDatasetValue() { python3 -c "import h5py,sys; print(h5py.File(sys.argv[1])[sys.argv[2]][()].item())" "${1}" "${2}"; }
    # 1=run config.yaml 2=key
    function GetConfigurationValue() { sed -n "s/^ *${2}: *\([^ #]*\).*/\1/p" "${1}" | head -n 1; }
    shopt -s nullglob
    # NOTE: Only look at the rank zero file.
    local RESTART_FILE LATEST_RESTART_FILE LATEST_RESTART_INDEX LATEST_RESTART_TIME
    local MAXIMUM_RESTART DELTA_T NITER_PER_RUN END_TIME_POINT LATEST_RESTART_FILE_NO_RANK
    LATEST_RESTART_FILE="$(for RESTART_FILE in GyselaX_fdistribu_d[0-9][0-9][0-9][0-9][0-9]_r00000.nc; do
        echo "$(GetDatasetValue "${RESTART_FILE}" "time_fdistribu") $(basename -- "${RESTART_FILE}")"
    done | sort -g | tail -1 | cut -d' ' -f2-)"
    shopt -u nullglob
    if [[ "${LATEST_RESTART_FILE}" == "" ]]; then
        echo "[ERROR] No (initial) restart found, you have to initialize the simulation first." >&2
        exit 1
    fi
    LATEST_RESTART_INDEX="$(GetDatasetValue "${LATEST_RESTART_FILE}" "id_run")"
    LATEST_RESTART_TIME="$(GetDatasetValue "${LATEST_RESTART_FILE}" "time_fdistribu")"
    MAXIMUM_RESTART="$(GetConfigurationValue "integrator.yaml" "max_runs")"
    DELTA_T="$(GetConfigurationValue "integrator.yaml" "deltat")"
    NITER_PER_RUN="$(GetConfigurationValue "integrator.yaml" "nbiter")"
    if [[ -z "${LATEST_RESTART_INDEX}" || -z "${LATEST_RESTART_TIME}" || -z "${MAXIMUM_RESTART}" || -z "${DELTA_T}" || -z "${NITER_PER_RUN}" ]]; then
        echo "[ERROR] Failed to read id_run/time_fdistribu from '${LATEST_RESTART_FILE}' or max_runs/deltat/nbiter from 'integrator.yaml'." >&2
        exit 1
    fi
    END_TIME_POINT="$(awk -v a="${MAXIMUM_RESTART}" -v b="${DELTA_T}" -v c="${NITER_PER_RUN}" 'BEGIN{print a*b*c}')"
    echo "[INFO] ################################################################################"
    echo "[INFO] # RESTART $(date --iso-8601=seconds)"
    echo "[INFO] # Wanted  simulation max_runs:   ${MAXIMUM_RESTART}"
    echo "[INFO] # Current restart    id_run:     ${LATEST_RESTART_INDEX}"
    echo "[INFO] # Wanted  simulation time point: ${END_TIME_POINT}"
    echo "[INFO] # Current restart    time point: ${LATEST_RESTART_TIME}"
    if awk -v t="${LATEST_RESTART_TIME}" -v e="${END_TIME_POINT}" 'BEGIN{exit !(t >= e)}'; then
        echo "[INFO] # In-simulation evolution has been processed: ${LATEST_RESTART_TIME} >= ${END_TIME_POINT}"
        echo "[INFO] ################################################################################"
        return 1
    fi
    if ((!(LATEST_RESTART_INDEX < MAXIMUM_RESTART))); then
        echo "[INFO] # All restart have been done, not scheduling another run: ${LATEST_RESTART_INDEX} >= ${MAXIMUM_RESTART}"
        echo "[INFO] ################################################################################"
        return 1
    fi
    if [[ "${LATEST_RESTART_TIME}" == "${PREVIOUS_RESTART_TIME:-}" ]]; then
        echo "[ERROR] # The last run did not produce a newer restart (still at time ${LATEST_RESTART_TIME}), stopping." >&2
        echo "[ERROR] ################################################################################" >&2
        exit 1
    fi
    PREVIOUS_RESTART_TIME="${LATEST_RESTART_TIME}"
    LATEST_RESTART_FILE_NO_RANK="${LATEST_RESTART_FILE%_r[0-9][0-9][0-9][0-9][0-9].nc}"
    sed -i "s|^\( *fdistribu_filename:\).*|\1 ${LATEST_RESTART_FILE_NO_RANK}|" "integrator.yaml"
    echo "[INFO] # (Re-)Starting the integrator with state: ${LATEST_RESTART_FILE_NO_RANK}"
    echo "[INFO] ################################################################################"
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

TIMEFORMAT="# Restart took %3R s"
while time Restart; do
    time srun --ntasks-per-node=8 --cpu-bind=none --mem-bind=none --label \
        -- "${SLURM_SUBMIT_DIR}/embind" \
        "./integrator" "integrator.yaml" "diagnostics.yaml"
done |& tee "${SLURM_JOB_ID}.log"
