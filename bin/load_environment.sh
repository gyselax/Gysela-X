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
if [ ! -d "gyselalibxx/toolchains" ]; then
    echo -e "\033[0;31mError\033[0m: gyselalibxx/toolchains was not found"
    cd "${path_backup}"
    return 1
fi
list_archs=$(find gyselalibxx/toolchains/ -type f -name environment.sh -exec dirname {} \; | cut -d/ -f3- | sort | uniq)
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

env_file="gyselalibxx/toolchains/${GX_ARCH}/environment.sh"
if [ ! -f "${env_file}" ]; then
    echo -e "\033[0;31mError\033[0m: '${env_file}' was not found (is your architecture valid?)"
    echo "Set it using 'export GX_ARCH=XXX' where 'XXX' is one of:"
    for a in $list_archs
    do
        echo -e "\t- ${a}"
    done
    cd "${path_backup}"
    return 1
fi

source "${env_file}"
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
    python -m pip install -e processing/
fi
python bin/check_python.py
status=$?
if [ $status -ne 0 ]; then
    echo -e "\033[0;31mError\033[0m: unable to setup a valid python environment"
    cd "${path_backup}"
    return 1
fi

echo -e ".. \033[0;32mOK\033[0m"



# Step 3: PDI
echo -e "\033[0;35mChecking PDI python module\033[0m"
python bin/check_python.py pdi
status=$?
if [ $status -ne 0 ]; then
    echo "  Setting path"
    source bin/set_pdi_pythonpath.sh
    python bin/check_python.py pdi
    status=$?
    if [ $status -ne 0 ]; then
        echo -e "\033[0;31mError\033[0m: unable to setup the pdi path"
        cd "${path_backup}"
        return 1
    fi
fi

echo -e ".. \033[0;32mOK\033[0m"


cd "${path_backup}"
return 0
