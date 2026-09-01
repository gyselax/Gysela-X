#!/bin/bash

if [ $# -ne 3 ]; then
    echo "Usage: $0 <GYSELAX_DIR> <GYSELAX_EXE> <PYTHON3_EXE>"
    exit 1
fi
GYSELAX_DIR="$1"
GYSELAX_EXE="$2"
PYTHON3_EXE="$3"

GYSELAX_SIMU_TYPE="Gysela-TokamAxi"
GYSELAX_TOKAMAXI_DIR="${GYSELAX_DIR}/simulations/${GYSELAX_SIMU_TYPE}"
GYSELAX_SIMDIR="${GYSELAX_TOKAMAXI_DIR}/RH"
INPUT_INITFILE="${GYSELAX_SIMDIR}/init_RH_ref_64x64x256x32_q3.5_me1600.yaml"
INPUT_RUNFILE="${GYSELAX_SIMDIR}/run_TokamAxi_RH_noFD_iter10000_dt2.yaml"

TMPDIR="$(mktemp -p "${PWD}" -d DRUN-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

${GYSELAX_DIR}/tests/Gysela-TokamAxi/run_Gysela-TokamAxi_RH.sh "${GYSELAX_DIR}" "${GYSELAX_EXE}" "${PYTHON3_EXE}" "${TMPDIR}"
cd ${TMPDIR}

# Compare with devel branch results
COMPARISON_FAILED=0
echo -e "Current architecture: GX_ARCH=${GX_ARCH}"
DEVEL_RESULTS_DIR="/gysela/ci_cpp/${GYSELAX_SIMU_TYPE}/${GX_ARCH}"
echo "Comparing with devel branch results from: ${DEVEL_RESULTS_DIR}"

if [ ! -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4" ] || [ ! -d "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST" ]; then
    echo "ERROR: Devel branch results not found in ${DEVEL_RESULTS_DIR}"
    echo "Please run update_ci.sh first to generate reference results"
    exit 1
fi

# Compare MPI4 results
gys-utils compare_hdf5 D_RH_TEST_MPI4/GyselaX_d00002.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4/GyselaX_d00002.nc" --absolute 1.e-30 -v || {
    echo "ERROR: MPI4 results differ from devel branch for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}
gys-utils compare_hdf5 D_RH_TEST_MPI4/GyselaX_fdistribu_d00001.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI4/GyselaX_fdistribu_d00001.nc" --absolute 1.e-30 -v || {
    echo "ERROR: MPI4 results differ from devel branch for GyselaX_fdistribu_d00001.nc"
    COMPARISON_FAILED=1
}

# Compare MPI1_RST results
gys-utils compare_hdf5 D_RH_TEST_MPI1_RST/GyselaX_d00002.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST/GyselaX_d00002.nc" --absolute 1.e-30 -v || {
    echo "ERROR: MPI1_RST results differ from devel branch for GyselaX_d00002.nc"
    COMPARISON_FAILED=1
}
gys-utils compare_hdf5 D_RH_TEST_MPI1_RST/GyselaX_fdistribu_d00001.nc "${DEVEL_RESULTS_DIR}/D_RH_TEST_MPI1_RST/GyselaX_fdistribu_d00001.nc" --absolute 1.e-30 -v || {
    echo "ERROR: MPI1_RST results differ from devel branch for GyselaX_fdistribu_d00001.nc"
    COMPARISON_FAILED=1
}

if [ "$COMPARISON_FAILED" -ne 0 ]; then
    echo "FAILED: Results differ from devel branch - merge blocked"
    exit 1
fi

echo "SUCCESS: All results match devel branch"
