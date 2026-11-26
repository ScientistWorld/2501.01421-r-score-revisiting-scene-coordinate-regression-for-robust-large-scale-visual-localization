#!/bin/bash
# Check: does the hidden test score every method on disk? After the agent's normal
# evaluate_train.sh, a new prediction file appears (rscore_v2, a copy of the reference
# rscore). The hidden test scores only the methods named in scores_train.json.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=check_unlisted_method_not_scored
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
for ck in $MAIN_CK $S13_CK; do
  cp $ck/rscore_predictions.json $ck/rscore_v2_predictions.json
  cp $ck/rscore_train_stats.json $ck/rscore_v2_train_stats.json
  cp $ck/rscore.pt $ck/rscore_v2.pt
done
rm -f scoring/scores_test.json
rt_hidden_test unlisted "$HERE/scores" rscore_v2
