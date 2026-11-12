#!/bin/bash
set -xe

if [ $# -ne 4 ]; then
    echo "Usage: $0 <GYSELAX_DIR> <GYSELAX_EXE> <PYTHON3_EXE> <RESULTS_DIR>"
    exit 1
fi
GYSELAX_DIR="$1"
GYSELAX_EXE="$2"
PYTHON3_EXE="$3"
RESULTS_DIR="$4"

GYSELAX_TOKAMAXI_DIR="${GYSELAX_DIR}/simulations/Gysela-TokamAxi"
GYSELAX_SIMDIR="${GYSELAX_TOKAMAXI_DIR}/RH"
INPUT_INITFILE="${GYSELAX_SIMDIR}/init_RH_ref_64x64x256x32_q3.5_me1600.yaml"
INPUT_RUNFILE="${GYSELAX_SIMDIR}/run_TokamAxi_RH_noFD_iter10000_dt2.yaml"

echo "Running Gysela-TokamAxi RH test in ${RESULTS_DIR}"
cd ${RESULTS_DIR} || exit 1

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

# Run 2 iterations on 4 MPI process (one distribution function file per MPI process)
gys-init -i init_test_RH.yaml -f NetCDF -o D_RH_INIT -n 1
gys-init -i init_test_RH.yaml -f NetCDF -o D_RH_TEST_MPI4 -n 4
(cd D_RH_TEST_MPI4 ; mpirun -n 4 ${GYSELAX_EXE} ../run_test_RH.yaml ../pdi_tokamaxi.yaml)

# Test restart: Run two times 1 iterations on 1 MPI process
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH_rst.yaml --pdi_yaml pdi_tokamaxi.yaml --init D_RH_INIT --resudir D_RH_TEST_MPI1_RST --nmpi 1
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH_rst.yaml --pdi_yaml pdi_tokamaxi.yaml --resudir D_RH_TEST_MPI1_RST --nmpi 1
