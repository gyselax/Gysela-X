#!/bin/bash
set -xe

if [ $# -lt 3 ] || [ $# -gt 5 ]
then
    echo "Usage: $0 <GYSELAX_SRCDIR> <GYSELAX_EXEC> <PYTHON3_EXE> [<RELATIVE_TOLERANCE> <ABSOLUTE_TOLERANCE>]"
    exit 1
fi
GYSELAX_SRCDIR="$1"
GYSELAX_EXEC="$2"
PYTHON3_EXE="$3"
SIMULATION_NAME="$4"
if [ -n "$5" ]
then
  RELATIVE_TOLERANCE="$5"
fi
if [ -n "$6" ]
then
  ABSOLUTE_TOLERANCE="$6"
fi

TMPDIR="$(mktemp -p "${PWD}" -d run-XXXXXXXXXX)"
echo "${TMPDIR} created"

#function finish {
#  rm -rf "${TMPDIR}"
#}
#trap finish EXIT QUIT ABRT KILL SEGV TERM STOP
cd ${TMPDIR}

GYSELAX_PYINIT="${GYSELAX_SRCDIR}/../processing/initialisation/"
${PYTHON3_EXE} ${TMPDIR}/gysela_io/initialisation/init_distribution.py -i ${TMPDIR}/gysela_io/initialisation/input_examples/input_params_ref4D.yaml -o ${TMPDIR}/GyselaX_twospecies16x32x128x64_00000.h5
python ${GYSELAX_PYINIT}/gyselaX_init.py -i ${GYSELAX_PYINIT}/input_examples/input_paramsTokamak_culham.yaml -o GyselaX_Tokamak_00000.h5

#VG#"${GYSELAX_EXEC}" --dump-config "${TMPDIR}/config.yml"
#VG#
#VG#"${GYSELAX_EXEC}" "${TMPDIR}/config.yml"
#VG#
#VG#${PYTHON3_EXE} ${GYSELAX_SRCDIR}/post-process/PythonScripts/compare_hdf5_results.py "${TMPDIR}/GyselaX_twospecies16x32x128x64_00000.h5" "${TMPDIR}/GyselaX_twospecies16x32x128x64_00001.h5" fdistribu -R ${RELATIVE_TOLERANCE} -A ${ABSOLUTE_TOLERANCE}
#VG#
