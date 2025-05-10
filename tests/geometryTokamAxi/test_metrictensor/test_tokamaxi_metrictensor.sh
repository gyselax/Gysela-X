#!/bin/bash
set -xe

if [ $# -lt 3 ] || [ $# -gt 5 ]
then
    echo "Usage: $0 <GYSELAX_SRCDIR> <TEST_EXEC> <PYTHON3_EXE> [<RELATIVE_TOLERANCE> <ABSOLUTE_TOLERANCE>]"
    exit 1
fi
GYSELAX_SRCDIR="$1"
TEST_EXEC="$2"
PYTHON3_EXE="$3"
if [ -n "$4" ]
then
  RELATIVE_TOLERANCE="$4"
fi
if [ -n "$5" ]
then
  ABSOLUTE_TOLERANCE="$5"
fi

TMPDIR="$(mktemp -p "${PWD}" -d run-XXXXXXXXXX)"
#VG#function finish {
#VG#  rm -rf "${TMPDIR}"
#VG#}
#VG#trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

cd ${TMPDIR}

GYSELAX_PROCESS_DIR="${GYSELAX_SRCDIR}/processing"
GYSELAX_PYINIT_DIR="${GYSELAX_PROCESS_DIR}/initialisation/"
${PYTHON3_EXE} ${GYSELAX_PYINIT_DIR}/gyselaX_init.py -i ${GYSELAX_PYINIT_DIR}/input_examples/input_paramsTokamAxi_culham.yaml -o GyselaX_TokamAxi_00000.h5
${TEST_EXEC}
${PYTHON3_EXE} ${GYSELAX_PROCESS_DIR}/utils/compare_files.py GyselaX_TokamAxi_00000.h5 GyselaX_TokamAxi_magnetconfig.h5 --absolute=1.e-20 -v

