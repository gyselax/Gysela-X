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
function finish {
  rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

cd ${TMPDIR}

DIR_PROCESS="${GYSELAX_SRCDIR}/processing"
DIR_TEST="${GYSELAX_SRCDIR}/tests/PDIreadwrite"
${PYTHON3_EXE} ${DIR_TEST}/test_readwriteRZ.py coordinatesRZ_00000.nc -v
${TEST_EXEC}
${PYTHON3_EXE} ${DIR_PROCESS}/utils/compare_files.py coordinatesRZ_00000.nc coordinatesRZ_00001.nc --absolute=1.e-20 -v