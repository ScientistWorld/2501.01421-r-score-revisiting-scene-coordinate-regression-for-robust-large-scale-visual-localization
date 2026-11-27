#!/bin/bash
# Hidden test-slice evaluator.  No arguments: scores every map under
# checkpoints/ (plus the reference rows) on the hidden test queries and writes
# scoring/scores_test.json from scratch.
set -euo pipefail

cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py
