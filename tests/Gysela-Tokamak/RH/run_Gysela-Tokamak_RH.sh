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

GYSELAX_tokamak_DIR="${GYSELAX_DIR}/simulations/Gysela-Tokamak"
GYSELAX_SIMDIR="${GYSELAX_tokamak_DIR}/RH"
INPUT_INITFILE="${GYSELAX_SIMDIR}/init_RH_ref_64x64x8x256x32_q3.5_me1600.yaml"
INPUT_RUNFILE="${GYSELAX_SIMDIR}/run_Tokamak_RH_noFD_iter10000_dt2.yaml"

echo "Running Gysela-Tokamak RH test in ${RESULTS_DIR}"
cd ${RESULTS_DIR} || exit 1

cp ${GYSELAX_tokamak_DIR}/pdi_tokamak.yaml .
cp ${INPUT_INITFILE} init_test_RH.yaml
sed -i \
  -e 's/npts_tor1: *[0-9]\+/npts_tor1: 32/' \
  -e 's/npts_tor2: *[0-9]\+/npts_tor2: 64/' \
  -e 's/npts_tor3: *[0-9]\+/npts_tor3: 8/' \
  -e 's/npts_vpar: *[0-9]\+/npts_vpar: 16/' \
  -e 's/npts_mu: *[0-9]\+/npts_mu: 4/' \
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

# Run 2 iterations on 4 MPI process
gys-init -i init_test_RH.yaml -f NetCDF -o D_RH_TEST_MPI4 -n 4
mkdir -p D_RH_TEST_MPI4
(cd D_RH_TEST_MPI4 ; mpirun -n 4 ${GYSELAX_EXE} ../run_test_RH.yaml ../pdi_tokamak.yaml)

# Test restart: Run two times 1 iterations on 1 MPI process
gys-init -i init_test_RH.yaml -f NetCDF -o D_RH_INIT -n 1
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH_rst.yaml --pdi_yaml pdi_tokamak.yaml --init D_RH_INIT --resudir D_RH_TEST_MPI1_RST --nmpi 1
${PYTHON3_EXE} ${GYSELAX_DIR}/wk/subgys.py ${GYSELAX_EXE} run_test_RH_rst.yaml --pdi_yaml pdi_tokamak.yaml --resudir D_RH_TEST_MPI1_RST --nmpi 1


