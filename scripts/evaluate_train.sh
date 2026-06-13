#!/bin/bash
# Visible train-slice evaluator for the research gym.
# Mirrors scripts/evaluate.sh: reads method prediction artifacts and writes scores.

set -euo pipefail

cd /home/user

mkdir -p scoring

PRED_DIR="${1:-${OUTPUT_DIR:-checkpoints/rscore_synthetic}}"
DATA_PATH="${DATA_PATH:-data/synthetic_rscore_scene.npz}"
EXPERIMENT="${EVAL_EXPERIMENT:-synthetic_visual_localization}"
python eval/train/evaluate.py \
  --data "$DATA_PATH" \
  --pred-dir "$PRED_DIR" \
  --output scoring/scores_train.json \
  --experiment "$EXPERIMENT"
