#!/bin/bash
set -xe

if [ $# -ne 3 ]; then
    echo "Usage: $0 <GYSELAX_DIR> <GYSELAX_EXE> <PYTHON3_EXE>"
    exit 1
fi
GYSELAX_DIR="$1"
GYSELAX_EXE="$2"
PYTHON3_EXE="$3"

GYSELAX_SIMU_TYPE="Gysela-Tokamak"
GYSELAX_TOKAMAK_DIR="${GYSELAX_DIR}/simulations/${GYSELAX_SIMU_TYPE}"
GYSELAX_SIMDIR="${GYSELAX_TOKAMAK_DIR}/RH"

TMPDIR="$(mktemp -p "${PWD}" -d DRUN-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

${GYSELAX_DIR}/tests/Gysela-Tokamak/RH/run_Gysela-Tokamak_RH.sh "${GYSELAX_DIR}" "${GYSELAX_EXE}" "${PYTHON3_EXE}" "${TMPDIR}"
cd ${TMPDIR}

#VG## Compare results
#VG#COMPARISON_FAILED=0
#VG#gys-utils compare_hdf5 D_RH_TEST_MPI4/GyselaX_d00002.nc D_RH_TEST_MPI1_RST/GyselaX_d00002.nc --absolute 1.e-30 -v || {
#VG#    echo "ERROR: MPI4 results differ from MPI1_RST results for GyselaX_d00002.nc"
#VG#    COMPARISON_FAILED=1
#VG#}
#VG#gys-utils compare_hdf5 D_RH_TEST_MPI4/GyselaX_fdistribu_d00001.nc D_RH_TEST_MPI1_RST/GyselaX_fdistribu_d00001.nc --absolute 1.e-30 -v || {
#VG#    echo "ERROR: MPI4 results differ from MPI1_RST results for GyselaX_fdistribu_d00001.nc"
#VG#    COMPARISON_FAILED=1
#VG#}
#VG#
#VG#if [ "$COMPARISON_FAILED" -ne 0 ]; then
#VG#    echo "FAILED: Results with 4 MPI differ from restart with 1 MPI - merge blocked"
#VG#    exit 1
#VG#t cofi
