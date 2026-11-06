#!/usr/bin/env bash

set -eu

source environment.sh

rm -rf python_environment
python -m venv python_environment
source python_environment/bin/activate

python -m pip install --upgrade pip
python -m pip install -e "${GYSELAX_DIRECTORY}/processing[devel-tools]"

gys-init --help
