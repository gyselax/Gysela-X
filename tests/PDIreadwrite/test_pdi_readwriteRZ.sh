#!/bin/bash
set -xe

if [ $# -lt 3 ] || [ $# -gt 5 ]
then
    echo "Usage: $0 <GYSELAX_SRCDIR> <TEST_EXEC> <PDI_YAML> <PYTHON3_EXE> [<RELATIVE_TOLERANCE> <ABSOLUTE_TOLERANCE>]"
    exit 1
fi
GYSELAX_SRCDIR="$1"
TEST_EXEC="$2"
PDI_YAML="$3"
PYTHON3_EXE="$4"
if [ -n "$4" ]
then
    RELATIVE_TOLERANCE="$5"
fi
if [ -n "$6" ]
then
    ABSOLUTE_TOLERANCE="$6"
fi

TMPDIR="$(mktemp -p "${PWD}" -d run-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

cd ${TMPDIR}

export PYTHONPATH=${PYTHONPATH}:${GYSELAX_SRCDIR}/processing

GYSELAX_PROCESS_DIR="${GYSELAX_SRCDIR}/processing"
GYSELAX_TEST_DIR="${GYSELAX_SRCDIR}/tests/PDIreadwrite"
${PYTHON3_EXE} ${GYSELAX_TEST_DIR}/test_readwriteRZ.py coordinatesRZ_00000.nc -v
${TEST_EXEC} ${PDI_YAML}
${PYTHON3_EXE} ${GYSELAX_PROCESS_DIR}/gyselax/utils/compare_files.py coordinatesRZ_00000.nc coordinatesRZ_00001.nc --absolute=1.e-16 -v
