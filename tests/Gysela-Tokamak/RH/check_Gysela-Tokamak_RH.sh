#!/bin/bash

# Return error code if any step fails
set -e

if [ $# -ne 2 ]; then
    echo "Usage: $0 <GYSELAX_DIR> <GYSELAX_EXE>"
    exit 1
fi
GYSELAX_DIR="$1"
GYSELAX_EXE="$2"

GYSELAX_SIMU_TYPE="Gysela-Tokamak"

TMPDIR="$(mktemp -p "${PWD}" -d DRUN-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

${GYSELAX_DIR}/tests/Gysela-Tokamak/RH/run_Gysela-Tokamak_RH.sh "${GYSELAX_DIR}" "${GYSELAX_EXE}" python "${TMPDIR}"
cd ${TMPDIR}

#VG## Compare with devel branch results
#VG#COMPARISON_FAILED=0
#VG#echo -e "Current architecture: GX_ARCH=${GX_ARCH}"
#VG#DEVEL_RESULTS_DIR="/gysela/ci_cpp/${GYSELAX_SIMU_TYPE}/${GX_ARCH}"
#VG#echo "Comparing with devel branch results from: ${DEVEL_RESULTS_DIR}"
#VG#
#VG#if [ ! -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4" ] || [ ! -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST" ]; then
#VG#    echo "ERROR: Devel branch results not found in ${DEVEL_RESULTS_DIR}"
#VG#    echo "Please run update_ci.sh first to generate reference results"
#VG#    exit 1
#VG#fi
#VG#
#VG## Compare MPI4 results
#VG#python ${GYSELAX_DIR}/tests/gyscomp_ci.py D_RH_TEST_MPI4 "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4/" -m GyselaX_fdistribu_d00001.nc -p 1e-8 || {
#VG#    echo "ERROR: MPI4 results differ from devel branch for GyselaX_fdistribu_d00001.nc"
#VG#    COMPARISON_FAILED=1
#VG#}
#VG#
#VG## Compare MPI1_RST results
#VG#python ${GYSELAX_DIR}/tests/gyscomp_ci.py D_RH_TEST_MPI1_RST "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST/" -m GyselaX_fdistribu_d00001.nc -p 1e-8 || {
#VG#    echo "ERROR: MPI1_RST results differ from devel branch for GyselaX_fdistribu_d00001.nc"
#VG#    COMPARISON_FAILED=1
#VG#}
#VG#
#VG#if [ "$COMPARISON_FAILED" -ne 0 ]; then
#VG#    echo "FAILED: Results differ from devel branch - merge blocked"
#VG#    exit 1
#VG#fi
#VG#
#VG#echo "SUCCESS: All results match devel branch"
