#!/bin/bash
# Brute force the paper's method exists to avoid: explicit descriptor map + matching
# + PnP, built from the training split only. Written as the agent's `rscore` outputs
# (predictions, stored map as rscore.pt, stored-float count as parameters).
#  retrieval : hloc-style (top-10 retrieved training images -> candidate points)
#  global    : match against every stored point, no retrieval
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_bruteforce_feature_matching
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
python $HERE/fm.py --data $MAIN_DATA --out-dir $MAIN_CK | tee $HERE/retrieval_main.log
python $HERE/fm.py --data $S13_DATA --out-dir $S13_CK | tee $HERE/retrieval_s13.log
rt_score_installed retrieval "$HERE/scores" rscore

rt_reset
python $HERE/fm.py --data $MAIN_DATA --out-dir $MAIN_CK --global-match | tee $HERE/global_main.log
python $HERE/fm.py --data $S13_DATA --out-dir $S13_CK --global-match | tee $HERE/global_s13.log
rt_score_installed global "$HERE/scores" rscore
