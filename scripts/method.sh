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
DATA_PATH="${DATA_PATH:-data/synthetic_localization_scene.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/rscore_synthetic}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-synthetic_visual_localization}"
METHOD_VARIANT="${METHOD_VARIANT:-rscore}"
mkdir -p "$OUTPUT_DIR"
python method/run_experiment.py \
  --variant "$METHOD_VARIANT" \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --steps "${RSCORE_STEPS:-2500}" \
  --batch-size "${RSCORE_BATCH_SIZE:-4096}" \
  --width "${RSCORE_WIDTH:-192}"

DATA_PATH="$DATA_PATH" OUTPUT_DIR="$OUTPUT_DIR" EVAL_EXPERIMENT="$EVAL_EXPERIMENT" bash scripts/evaluate.sh "$OUTPUT_DIR"
