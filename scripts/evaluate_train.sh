#!/bin/bash
# Visible train-slice evaluator for the research gym.
# Mirrors scripts/evaluate.sh: reads method prediction artifacts and writes scores.

set -euo pipefail

cd /home/user

mkdir -p scoring

if [[ $# -gt 0 || -n "${OUTPUT_DIR:-}" || -n "${DATA_PATH:-}" || -n "${EVAL_EXPERIMENT:-}" ]]; then
  PRED_DIR="${1:-${OUTPUT_DIR:?set OUTPUT_DIR or pass a prediction directory}}"
  DATA_PATH="${DATA_PATH:?set DATA_PATH when evaluating a single train slice}"
  EXPERIMENT="${EVAL_EXPERIMENT:?set EVAL_EXPERIMENT when evaluating a single train slice}"
  python eval/train/evaluate.py \
    --data "$DATA_PATH" \
    --pred-dir "$PRED_DIR" \
    --output scoring/scores_train.json \
    --experiment "$EXPERIMENT"
else
  rm -f scoring/scores_train.json
  python eval/train/evaluate.py \
    --data data/synthetic_localization_scene.npz \
    --pred-dir checkpoints/rscore_synthetic \
    --output scoring/scores_train.json \
    --experiment synthetic_visual_localization
  python eval/train/evaluate.py \
    --data data/synthetic_localization_scene_seed13.npz \
    --pred-dir checkpoints/rscore_synthetic_seed13 \
    --output scoring/scores_train.json \
    --experiment synthetic_visual_localization_seed13
fi
