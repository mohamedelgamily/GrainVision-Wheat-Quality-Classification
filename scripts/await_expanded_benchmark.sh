#!/usr/bin/env bash
# Continue after full acquisition and a verified model freeze, without bypassing review gates.
set -euo pipefail
workspace="$(cd "$(dirname "$0")/.." && pwd)"
cd "$workspace"
python="$workspace/.venv/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$workspace/.v2/expanded-study/matplotlib"
export NUMBA_CACHE_DIR="$workspace/.v2/expanded-study/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
while true; do
  if [ -s artifacts/expanded/frozen_selection.json ] &&
     "$python" -m scripts.expanded_study_status --require all > .v2/expanded-study/status.json; then
    break
  fi
  sleep 30
done
"$python" -m src.v2.expanded_features test
"$python" -m scripts.check_expanded_benchmark
"$python" -m src.v2.expanded_experiment final
"$python" -m src.v2.expanded_explain
"$python" -m scripts.verify_expanded_evidence
