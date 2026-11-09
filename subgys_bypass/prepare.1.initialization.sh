#!/usr/bin/env bash

set -eu

source environment.sh

echo "Initializing for: '${CASE_INITIALIZATION_CONFIGURATION}' in '${CASE_RESULT_DIRECTORY}'"

gys-init \
    --input_file "${CASE_INITIALIZATION_CONFIGURATION}" \
    --format_files NetCDF \
    --output_folder "${CASE_RESULT_DIRECTORY}" \
    --plots \
    --threads 8
