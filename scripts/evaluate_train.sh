#!/bin/bash
# Train-slice (visible validation queries) evaluator.  No arguments: scores
# every map under checkpoints/ and writes scoring/scores_train.json.
set -euo pipefail

cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py
