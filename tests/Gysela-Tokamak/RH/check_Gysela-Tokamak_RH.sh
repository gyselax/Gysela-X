#!/bin/bash

# Return error code if any step fails
set -e

if [ $# -ne 2 ]; then
    echo "Usage: $0 <GYSELAX_DIR> <GYSELAX_EXE>"
    exit 1
fi
GYSELAX_DIR="$1"
GYSELAX_EXE="$2"

TMPDIR="$(mktemp -p "${PWD}" -d DRUN-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

GYSELAX_SIMU_TYPE="Gysela-Tokamak/RH"
${GYSELAX_DIR}/tests/${GYSELAX_SIMU_TYPE}/run_Gysela-Tokamak_RH.sh "${GYSELAX_DIR}" "${GYSELAX_EXE}" python "${TMPDIR}"
cd ${TMPDIR}

# Compare with devel branch results
COMPARISON_FAILED=0
echo -e "Current architecture: GX_ARCH=${GX_ARCH}"
DEVEL_RESULTS_DIR="/gysela/ci_cpp/${GX_ARCH}/${GYSELAX_SIMU_TYPE}"
echo "Comparing with reference results from: ${DEVEL_RESULTS_DIR}"

if [ ! -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4" ] || [ ! -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST" ]; then
    echo "ERROR: Reference results not found in ${DEVEL_RESULTS_DIR}"
    echo "Please run update_ci.sh first to generate reference results"
    exit 1
fi

# Reference results written by a version without the diagnostics/ folder keep the file at the root of the run folder
REF_SUBDIR=""
[ -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4/diagnostics" ] && REF_SUBDIR="diagnostics/"

# Compare MPI4 results
gys-utils compare_hdf5 D_RH_TEST_MPI4/diagnostics/GyselaX_d00002.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4/${REF_SUBDIR}GyselaX_d00002.nc" --relative 5.e-7 --var "density_GC, parallel_pressure_GC, perpendicular_pressure_GC" -v || {
    echo "ERROR: MPI4 results differ from reference results for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}
gys-utils compare_hdf5 D_RH_TEST_MPI4/diagnostics/GyselaX_d00002.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4/${REF_SUBDIR}GyselaX_d00002.nc" --absolute 1.e-4 --var "electrostatic_potential, parallel_momentum" -v || {
    echo "ERROR: MPI4 results differ from reference results for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}

# Compare MPI1_RST results
gys-utils compare_hdf5 D_RH_TEST_MPI1_RST/diagnostics/GyselaX_d00002.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST/${REF_SUBDIR}GyselaX_d00002.nc" --relative 5.e-7 --var "density_GC, parallel_pressure_GC, perpendicular_pressure_GC" -v || {
    echo "ERROR: MPI1_RST results differ from reference results for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}

if [ "$COMPARISON_FAILED" -ne 0 ]; then
    echo "FAILED: Results differ from reference results - merge blocked"
    exit 1
fi

echo "SUCCESS: All results match reference results"
