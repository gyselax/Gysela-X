#!/bin/bash
set -xe

if [ $# -lt 3 ] || [ $# -gt 5 ]
then
    echo "Usage: $0 <GYSELAX_SRCDIR> <TEST_EXEC> <PYTHON3_EXE>"
    exit 1
fi
GYSELAX_SRCDIR="$1"
TEST_EXEC="$2"
PYTHON3_EXE="$3"
ABSOLUTE_ERROR=1.e-1

TMPDIR="$(mktemp -p "${PWD}" -d run-XXXXXXXXXX)"
function finish {
  rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

cd ${TMPDIR}

export PYTHONPATH=${PYTHONPATH}:${GYSELAX_SRCDIR}/processing

GYSELAX_PROCESS_DIR="${GYSELAX_SRCDIR}/processing"
GYSELAX_PYINIT_DIR="${GYSELAX_PROCESS_DIR}/initialisation/"
${PYTHON3_EXE} ${GYSELAX_PYINIT_DIR}/gyselaX_init.py -i ${GYSELAX_PYINIT_DIR}/input_examples/input_paramsTokamAxi_culham.yaml -o GyselaX_TokamAxi_00000.h5
${TEST_EXEC}
echo "TODO: Understand why the absolute value is larger than ${ABSOLUTE_ERROR}."
${PYTHON3_EXE} ${GYSELAX_PROCESS_DIR}/utils/compare_files.py GyselaX_TokamAxi_00000.h5 GyselaX_TokamAxi_magnetconfig.h5 --absolute=${ABSOLUTE_ERROR} -v

