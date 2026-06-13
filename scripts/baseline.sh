#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

NAME="${1:-glace}"
if [ "$NAME" != "glace" ]; then
  echo "Only the GLACE-style baseline is implemented for this reproduction." >&2
  exit 2
fi

bash scripts/download.sh
mkdir -p checkpoints/rscore_synthetic
python baseline/run_glace.py \
  --data data/synthetic_rscore_scene.npz \
  --output-dir checkpoints/rscore_synthetic \
  --steps "${RSCORE_STEPS:-2500}" \
  --batch-size "${RSCORE_BATCH_SIZE:-4096}" \
  --width "${RSCORE_WIDTH:-192}"

bash scripts/evaluate.sh checkpoints/rscore_synthetic
