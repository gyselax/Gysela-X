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
echo "${TMPDIR} created"

#function finish {
#  rm -rf "${TMPDIR}"
#}
#trap finish EXIT QUIT ABRT KILL SEGV TERM STOP
cd ${TMPDIR}

GYSELAX_PYINIT="${GYSELAX_SRCDIR}/processing/initialisation/"
${PYTHON3_EXE} ${GYSELAX_PYINIT}/gyselaX_init.py -i ${GYSELAX_PYINIT}/input_examples/input_paramsTokamAxi_culham.yaml -o GyselaX_TokamAxi_00000.h5
${TEST_EXEC}
#h5diff GyselaX_TokamAxi_00000.h5 GyselaX_TokamAxi_00001.h5
h5diff --exclude-attribute / --exclude-attribute /B_norm --exclude-attribute /R_coord --exclude-attribute /Z_coord GyselaX_TokamAxi_00001.h5 GyselaX_TokamAxi_00000.h5
