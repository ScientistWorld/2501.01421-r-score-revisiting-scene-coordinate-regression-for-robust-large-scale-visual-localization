#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

bash scripts/download.sh
mkdir -p checkpoints/rscore_synthetic
python method/run_experiment.py \
  --variant rscore \
  --data data/synthetic_rscore_scene.npz \
  --output-dir checkpoints/rscore_synthetic \
  --steps "${RSCORE_STEPS:-2500}" \
  --batch-size "${RSCORE_BATCH_SIZE:-4096}" \
  --width "${RSCORE_WIDTH:-192}"

bash scripts/evaluate.sh checkpoints/rscore_synthetic
