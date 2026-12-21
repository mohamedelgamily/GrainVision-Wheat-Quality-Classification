#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python="${GRAINVISION_PYTHON:-.venv/bin/python}"
if [[ ! -f frontend/dist/index.html ]]; then
  mkdir -p .v2/grainvision
  npm --prefix frontend --cache "$PWD/.v2/grainvision/npm-cache" ci
  npm --prefix frontend run build
fi
mkdir -p .v2/grainvision/{matplotlib,numba}
export MPLCONFIGDIR="$PWD/.v2/grainvision/matplotlib"
export NUMBA_CACHE_DIR="$PWD/.v2/grainvision/numba"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
exec "$python" -m uvicorn src.v2.grainvision_api:app --host 127.0.0.1 --port "${GRAINVISION_PORT:-8502}"
