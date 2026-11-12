#!/usr/bin/env bash

export GYSELAX_ARCHITECTURE="mi250.hipcc.adastra.spack"
export GYSELAX_BUILD_DIRECTORY="build.mi250x"

export CASE_DIRECTORY="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]:-${0}}")")"
export GYSELAX_DIRECTORY="${CASE_DIRECTORY}/.."

source -- "${GYSELAX_DIRECTORY}/gyselalibxx/toolchains/${GYSELAX_ARCHITECTURE}/environment.sh"

if [ -f "python_environment/bin/activate" ]; then
    source python_environment/bin/activate
fi

################################################################################
# Case definition

########################################
# TokamAxi

if [ -z "${CASE_RESULT_DIRECTORY+x}" ]; then
    CASE_RESULT_DIRECTORY="${CASE_DIRECTORY}/results"
fi

# Also in processing/gyselax/initialisation/input_examples/../yaml
CASE_INITIALIZATION_CONFIGURATION="${CASE_DIRECTORY}/configurations/tokamaxi/homam/init_RH_ref_64x64x256x32_q3.5_me1600.yaml"
# CASE_INITIALIZATION_CONFIGURATION="${CASE_DIRECTORY}/configurations/tokamaxi/homam2/init_params.yaml"

CASE_INTEGRATOR_BINARY="${GYSELAX_DIRECTORY}/${GYSELAX_BUILD_DIRECTORY}/simulations/Gysela-TokamAxi/Gysela-TokamAxi"

if [ -z "${CASE_INTEGRATOR_CONFIGURATION+x}" ]; then
    CASE_INTEGRATOR_CONFIGURATION="${CASE_DIRECTORY}/configurations/tokamaxi/homam/run_TokamAxi_RH_noFD_iter3000_dt2.yaml"
    # CASE_INTEGRATOR_CONFIGURATION="${CASE_DIRECTORY}/configurations/tokamaxi/homam2/run_gyselax_params_nu_0.yaml"
    # CASE_INTEGRATOR_CONFIGURATION="${CASE_DIRECTORY}/configurations/tokamaxi/homam2/run_gyselax_params_nu_0O1.yaml"
fi

CASE_DIAGNOSTICS_CONFIGURATION="${GYSELAX_DIRECTORY}/simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml"

########################################
# Stellarator

################################################################################

export CASE_RESULT_DIRECTORY
export CASE_INITIALIZATION_CONFIGURATION
export CASE_INTEGRATOR_BINARY
export CASE_INTEGRATOR_CONFIGURATION
export CASE_DIAGNOSTICS_CONFIGURATION
