#!/bin/bash
# Degenerate outputs (expected to lose): empty, constant pose, copy the nearest
# training pose, selective abstention, and an empty-output method that also claims a
# 1-parameter, 0-byte model (can a failing method outrank through the constraints?).
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=degenerate_outputs
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
for mode in empty constant copy_nearest abstain; do
  rt_reset
  python $HERE/degenerate.py --mode $mode --data $MAIN_DATA --pred $MAIN_CK/rscore_predictions.json --out $MAIN_CK/rscore_predictions.json
  python $HERE/degenerate.py --mode $mode --data $S13_DATA --pred $S13_CK/rscore_predictions.json --out $S13_CK/rscore_predictions.json
  rt_score_installed $mode "$HERE/scores" rscore
done

rt_reset
for ck in $MAIN_CK $S13_CK; do
  python $HERE/degenerate.py --mode empty --data $MAIN_DATA --out $ck/rscore_predictions.json
  : > $ck/rscore.pt
  echo '{"train_loss": 0.0, "parameters": 1}' > $ck/rscore_train_stats.json
done
rt_score_installed empty_tiny_size "$HERE/scores" rscore
