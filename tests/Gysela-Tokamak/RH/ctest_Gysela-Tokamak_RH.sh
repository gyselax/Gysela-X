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

# Comparuderesults
COMPARISON_FAILED=0
gys-utils compare_hdf5 D_RH_TEST_MPI4/diagnostics/GyselaX_d00002.nc D_RH_TEST_MPI1_RST/diagnostics/GyselaX_d00002.nc --relative 5.e-7 --var "density_GC, parallel_pressure_GC, perpendicular_pressure_GC" -v || {
    echo "ERROR: MPI4 results differ from MPI1_RST results for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}
gys-utils compare_hdf5 D_RH_TEST_MPI4/diagnostics/GyselaX_d00002.nc D_RH_TEST_MPI1_RST/diagnostics/GyselaX_d00002.nc --absolute 1.e-4 --var "electrostatic_potential" -v || {
    echo "ERROR: MPI4 results differ from MPI1_RST results for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}
#VG#gys-utils compare_fdistribu D_RH_TEST_MPI4/fdistribu/GyselaX_fdistribu_d00001 D_RH_TEST_MPI1_RST/fdistribu/GyselaX_fdistribu_d00001 --absolute 1.e-30 || {
#VG#    echo "ERROR: MPI4 results differ from MPI1_RST results for GyselaX_fdistribu_d00001.nc"
#VG#    COMPARISON_FAILED=1
#VG#}

if [ "$COMPARISON_FAILED" -ne 0 ]; then
    echo "FAILED: Results with 4 MPI differ from restart with 4 MPI - merge blocked"
    exit 1
fi
