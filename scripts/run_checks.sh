#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/build_full_notebook.py
python3 scripts/pyflakes_notebook.py
PYTHONPATH=src python3 -m pytest tests/ -q
if [[ "${SKIP_NBEXECUTE:-1}" != "1" ]]; then
  jupyter nbconvert --to notebook --execute notebooks/avo_deep2.ipynb \
    --inplace --ExecutePreprocessor.timeout="${NBEXECUTE_TIMEOUT:-7200}"
fi