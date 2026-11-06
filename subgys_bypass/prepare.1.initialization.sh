#!/usr/bin/env bash

set -eu

source environment.sh

gys-init \
    --input_file "${CASE_INITIALIZATION_CONFIGURATION}" \
    --format_files NetCDF \
    --output_folder "${CASE_RESULT_DIRECTORY}" \
    --plots \
    --threads 8
