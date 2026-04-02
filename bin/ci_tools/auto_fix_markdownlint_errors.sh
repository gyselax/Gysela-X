#!/usr/bin/env bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

GYSELAX_ROOT_DIR=${SCRIPT_DIR}/../..

cd ${GYSELAX_ROOT_DIR}
docker run -v "$(pwd)":/app -w /app node:25-slim sh -c 'npm install markdownlint-cli2 --global; markdownlint-cli2 --config "./gyselalibxx/.markdownlint.json" "**/*.md" "!gyselalibxx" "!.gitlab" --fix'
