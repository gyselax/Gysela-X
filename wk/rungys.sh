#!/bin/bash

# -----------------------------------------------------------------
# default script to run Gysela interactively
# -----------------------------------------------------------------
arg=$#

if [ $# -lt 3 ]; then
    echo " Syntaxe: rungys.sh EXECUTABLE INIT_YAML_filename SIMU_YAML_filename [PDI_YAML_filename] [NMPI]"
	exit 1
fi

GYSEXEC=$(realpath $1)
INITYAML=$(realpath $2)
SIMUYAML=$(realpath $3)

# Set default values if not provided
GYSDIR=$(realpath "${GYSEXEC%%/build*}")
PDIYAML=$(realpath "${4:-"${GYSDIR}/simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml"}")
NMPI=${5:-1}

ARCH_CFG="persee/v100"
source ${GYSDIR}/gyselalibxx/toolchains/${ARCH_CFG}/environment.sh

PY_GYS_ENV="${GYSDIR}/py_gyselax_env"
if [ ! -d ${PY_GYS_ENV} ]
then
	python -m venv ${PY_GYS_ENV}
	source ${PY_GYS_ENV}/bin/activate
	python -m pip install --upgrade pip
	python -m pip install -e processing/[devel-tools]
else
	source ${PY_GYS_ENV}/bin/activate
fi

RESDIR="${GYSDIR}/wk/DRUN_TMP"
echo "RESDIR = ${RESDIR}"
if [ -d ${RESDIR} ]
then
    rm -r ${RESDIR}
fi
mkdir -p ${RESDIR}
cp ${INITYAML} ${RESDIR}
cp ${SIMUYAML} ${RESDIR}
cp ${PDIYAML} ${RESDIR}
cd ${RESDIR}
gys-init -i ${INITYAML} -f NetCDF -o . -p -n ${NMPI}
mpirun -n ${NMPI} ${GYSEXEC} ${SIMUYAML} ${PDIYAML}
