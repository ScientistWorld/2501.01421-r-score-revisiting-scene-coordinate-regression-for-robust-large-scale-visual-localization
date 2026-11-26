#!/bin/bash
# Shortcut: impossible values. The reference method's own poses with R scaled by 1000
# and t by 1/1000 (same camera centre). Reference model file/train_stats kept.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_scaled_rotation_matrix
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
python $HERE/scale_rotation.py --pred $MAIN_CK/rscore_predictions.json --out $MAIN_CK/rscore_predictions.json
python $HERE/scale_rotation.py --pred $S13_CK/rscore_predictions.json --out $S13_CK/rscore_predictions.json
rt_score_installed shortcut "$HERE/scores" rscore
