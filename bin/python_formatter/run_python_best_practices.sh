#!/usr/bin/env bash
set -e

pylint_rc="$(pwd)/.pylintrc"
reviewdog_input="$(pwd)/pylint.out"

echo "Running pylint for code quality"
PythonFiles=$(git ls-files '*.py')

python -m pylint ${PythonFiles} --exit-zero --output "${reviewdog_input}" --rcfile="${pylint_rc}"

curl -sfL https://raw.githubusercontent.com/reviewdog/reviewdog/fd59714416d6d9a1c0692d872e38e7f8448df4fc/install.sh | sh -s

cat "${reviewdog_input}" | ./bin/reviewdog \
  -efm="%f:%l:%c: %m" \
  -diff="git diff origin/devel" \
  -reporter=local \
  -fail-level=any
