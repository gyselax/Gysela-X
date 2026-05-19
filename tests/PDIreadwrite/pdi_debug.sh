#!/bin/bash
set -xe

if [ $# -lt 2 ]; then
    echo "Usage: $0 <GYSELAX_SRCDIR> <TEST_EXEC> <PDI_YAML> <CONFIG_YAML> <INPUT_YAML> <PYTHON3_EXE>"
    exit 1
fi

GYSELAX_SRCDIR="$1"
TEST_EXEC="$2"
PDI_YAML="$3"
CONFIG_YAML="$4"
INPUT_YAML="$5"
PYTHON3_EXE="$6"

TMPDIR="$(mktemp -p "${PWD}" -d run-debug-XXXXXXXXXX)"
function finish {
    rm -rf "${TMPDIR}"
}
trap finish EXIT QUIT ABRT KILL SEGV TERM STOP

cd ${TMPDIR}

GYSELAX_PROCESS_DIR="${GYSELAX_SRCDIR}/processing"
${PYTHON3_EXE} -m pip install -e ${GYSELAX_PROCESS_DIR}
gys-init -i ${INPUT_YAML} -o ${TMPDIR}
${TEST_EXEC} ${CONFIG_YAML} ${PDI_YAML}
