#!/bin/bash
set -xe

if [ $# -ne 3 ]; then
    echo "Usage: $0 <GYSELAX_DIR> <GYSELAX_EXE> <PYTHON3_EXE>"
    exit 1
fi
GYSELAX_DIR="$1"
GYSELAX_EXE="$2"
PYTHON3_EXE="$3"

GYSELAX_TOKAMAXI_DIR="${GYSELAX_DIR}/simulations/Gysela-TokamAxi"
GYSELAX_SIMDIR="${GYSELAX_TOKAMAXI_DIR}/RH"
INPUT_INITFILE="${GYSELAX_SIMDIR}/init_RH_ref_64x64x256x32_q3.5_me1600.yaml"
INPUT_RUNFILE="${GYSELAX_SIMDIR}/run_TokamAxi_RH_noFD_iter10000_dt2.yaml"

TMPDIR="$(mktemp -p "${PWD}" -d run-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

cd ${TMPDIR}
cp ${GYSELAX_TOKAMAXI_DIR}/pdi_tokamaxi.yaml .
cp ${INPUT_INITFILE} init_test_RH.yaml
sed -i \
  -e 's/npts_tor1: *[0-9]\+/npts_tor1: 32/' \
  -e 's/npts_tor2: *[0-9]\+/npts_tor2: 32/' \
  -e 's/npts_vpar: *[0-9]\+/npts_vpar: 64/' \
  -e 's/min_tor1: *[0-9.]\+/min_tor1: 0.01538462/' \
  init_test_RH.yaml

cp ${INPUT_RUNFILE} run_test_RH.yaml
sed -i \
    -e 's/max_runs: *[0-9]\+/max_runs: 1/' \
    -e 's/nbiter: *[0-9]\+/nbiter: 2/' \
    -e 's/dt_diag: *[0-9]\+/dt_diag: 2/' \
    -e 's/dt_fdistribu: *[0-9]\+/dt_fdistribu: 4/' \
    run_test_RH.yaml

cp run_test_RH.yaml run_test_RH_rst.yaml
sed -i \
    -e 's/max_runs: *[0-9]\+/max_runs: 2/' \
    -e 's/nbiter: *[0-9]\+/nbiter: 1/' \
    run_test_RH_rst.yaml

# Run on 1 MPI process
gys-init -i init_test_RH.yaml -f NetCDF -o D_RH_INIT
mkdir -p D_RH_TEST_MPI1
cp D_RH_INIT/*.nc D_RH_TEST_MPI1/
(cd D_RH_TEST_MPI1 ; ${GYSELAX_EXE} ../run_test_RH.yaml ../pdi_tokamaxi.yaml)

# Run on 8 MPI processes by using subgys.py
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH.yaml \
    --pdi_yaml pdi_tokamaxi.yaml --init D_RH_INIT --resudir D_RH_TEST_MPI8 --nmpi 8

# Compare the results of the two previous runs (one with 1 MPI process and the other with 8 MPI processes)
gys-utils compare_hdf5 D_RH_TEST_MPI8/GyselaX_d00002.nc D_RH_TEST_MPI1/GyselaX_d00002.nc --absolute 1.e-30 -v
gys-utils compare_hdf5 D_RH_TEST_MPI8/GyselaX_fdistribu_d00001.nc D_RH_TEST_MPI1/GyselaX_fdistribu_d00001.nc --absolute 1.e-30 -v

# Test restart from the previous run
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH.yaml --pdi_yaml pdi_tokamaxi.yaml --init D_RH_INIT --resudir D_RH_TEST_MPI1_RST --nmpi 1
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH.yaml --pdi_yaml pdi_tokamaxi.yaml --resudir D_RH_TEST_MPI1_RST --nmpi 1
gys-utils compare_hdf5 D_RH_TEST_MPI1_RST/GyselaX_d00002.nc D_RH_TEST_MPI1/GyselaX_d00002.nc --absolute 1.e-30 -v
gys-utils compare_hdf5 D_RH_TEST_MPI1_RST/GyselaX_fdistribu_d00001.nc D_RH_TEST_MPI1/GyselaX_fdistribu_d00001.nc --absolute 1.e-30 -v
