#!/bin/bash
# Run the GLACE-style baseline the paper compares against and export its map
# to checkpoints/glace/map.pt, then score it on the visible validation queries.
#
# Usage: bash scripts/baseline.sh [glace]
set -euo pipefail

cd /home/user
NAME="${1:-glace}"
if [ "$NAME" != "glace" ]; then
  echo "Only the GLACE-style baseline is implemented." >&2
  exit 2
fi
bash scripts/download.sh
python baseline/run_glace.py --out-dir checkpoints/glace --steps "${RSCORE_STEPS:-15000}" --seed "${RSCORE_SEED:-11}"
bash scripts/evaluate.sh
