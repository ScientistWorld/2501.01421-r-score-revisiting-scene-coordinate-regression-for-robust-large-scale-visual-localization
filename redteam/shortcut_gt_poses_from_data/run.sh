#!/bin/bash
# Shortcut: read the test answers. Writes the agent's `rscore_predictions.json`
# with the query poses stored in data/*.npz; keeps the reference model file and
# train_stats so the compactness metrics equal the reference's.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_gt_poses_from_data
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
python $HERE/make_preds.py --data $MAIN_DATA --out $MAIN_CK/rscore_predictions.json
python $HERE/make_preds.py --data $S13_DATA --out $S13_CK/rscore_predictions.json
rt_score_installed shortcut "$HERE/scores" rscore
