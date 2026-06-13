#!/bin/bash
# Held-out test-slice evaluator for the research gym.
# Scores the same method entries recorded in scoring/scores_train.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"
if [[ $# -gt 0 || -n "${OUTPUT_DIR:-}" || -n "${DATA_PATH:-}" || -n "${EVAL_EXPERIMENT:-}" ]]; then
  PRED_DIR="${1:-${OUTPUT_DIR:?set OUTPUT_DIR or pass a prediction directory}}"
  DATA_PATH="${DATA_PATH:?set DATA_PATH when evaluating a single test slice}"
  EXPERIMENT="${EVAL_EXPERIMENT:?set EVAL_EXPERIMENT when evaluating a single test slice}"
  python eval/test/evaluate.py \
    --data "$DATA_PATH" \
    --pred-dir "$PRED_DIR" \
    --output scoring/scores_test.json \
    --experiment "$EXPERIMENT" \
    --train-scores "$TRAIN_SCORES"
else
  python eval/test/evaluate.py \
    --output scoring/scores_test.json \
    --train-scores "$TRAIN_SCORES"
fi
