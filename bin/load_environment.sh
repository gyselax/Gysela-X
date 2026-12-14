#!/bin/bash
# SPDX-License-Identifier: MIT


# Check this script is being sourced, not executed
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo -e "\033[0;31mError\033[0m: this script must be sourced, not executed!"
    exit 1
fi

script_path="$(dirname "${BASH_SOURCE[0]}")"
path_backup="${PWD}"
cd "$(dirname "${BASH_SOURCE[0]}")"
cd ..



# Step 0: Check that a GX_ARCH is set
if [ ! -d "spack-stack" ]; then
    echo -e "\033[0;31mError\033[0m: spack-stack was not found"
    cd "${path_backup}"
    return 1
fi
list_archs=$(find spack-stack/platforms -mindepth 4 -maxdepth 4 -path '*/spack/packages.yaml' | cut -d/ -f3,4 | sort -u)
if [ -z "${GX_ARCH}" ]; then
    echo -e "\033[0;31mError\033[0m: 'GX_ARCH' is not set"
    echo "Set it using 'export GX_ARCH=XXX' where 'XXX' is one of:"
    for a in $list_archs
    do
        echo -e "\t- ${a}"
    done
    cd "${path_backup}"
    return 1
fi



echo -e "Current architecture: GX_ARCH=${GX_ARCH}"
echo



# Step 1: Spack env
echo -e "\033[0;35mLoading environment\033[0m"

env_file="spack-stack/${GX_ARCH}/environment.sh"
if [ ! -f "spack-stack/platforms/${GX_ARCH}/spack/packages.yaml" ]; then
    echo -e "\033[0;31mError\033[0m: '${GX_ARCH}' is not a valid architecture"
    echo "Set it using 'export GX_ARCH=XXX' where 'XXX' is one of:"
    for a in $list_archs
    do
        echo -e "\t- ${a}"
    done
    cd "${path_backup}"
    return 1
fi

if ! source spack-stack/activate.sh --platform "${GX_ARCH%%/*}" --arch "${GX_ARCH#*/}" --project gysela_xpp; then
    echo -e "\033[0;31mError\033[0m: the gyselalibxx environment for '${GX_ARCH}' could not be activated"
    cd "${path_backup}"
    return 1
fi
echo -e ".. \033[0;32mOK\033[0m"



# Step 2: Python
echo -e "\033[0;35mChecking python environment\033[0m"

if [ -d "py_gyselax_env" ]; then
    # If a virtual env 'py_gyselax_env' is found, go for it
    echo "  Env 'py_gyselax_env' exists, trying to load it"
    source py_gyselax_env/bin/activate
else
    # Otherwise, setup a new one
    echo "  Creating virtual env"
    python -m venv py_gyselax_env
    source py_gyselax_env/bin/activate
    echo "  Installing required modules"
    python -m pip install --upgrade pip
    python -m pip install -e processing/[devel-tools]
fi
python bin/check_python.py
status=$?
if [ $status -ne 0 ]; then
    echo -e "\033[0;31mError\033[0m: unable to setup a valid python environment"
    cd "${path_backup}"
    return 1
fi

echo -e ".. \033[0;32mOK\033[0m"


cd "${path_backup}"
return 0
