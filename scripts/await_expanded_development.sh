#!/usr/bin/env bash
# Wait only for the declared development cohort. All evidence gates still apply.
set -euo pipefail
workspace="$(cd "$(dirname "$0")/.." && pwd)"
cd "$workspace"
python="$workspace/.venv/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$workspace/.v2/expanded-study/matplotlib"
mkdir -p "$MPLCONFIGDIR"
while ! "$python" -m scripts.expanded_study_status --require development > .v2/expanded-study/status.json; do
  sleep 30
done
"$python" -m src.v2.expanded_features development
"$python" -m src.v2.expanded_experiment development
