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
DATA_PATH="${DATA_PATH:-data/synthetic_localization_scene.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/rscore_synthetic}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-synthetic_visual_localization}"
mkdir -p "$OUTPUT_DIR"
python baseline/run_glace.py \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --steps "${RSCORE_STEPS:-2500}" \
  --batch-size "${RSCORE_BATCH_SIZE:-4096}" \
  --width "${RSCORE_WIDTH:-192}"

DATA_PATH="$DATA_PATH" OUTPUT_DIR="$OUTPUT_DIR" EVAL_EXPERIMENT="$EVAL_EXPERIMENT" bash scripts/evaluate.sh "$OUTPUT_DIR"
