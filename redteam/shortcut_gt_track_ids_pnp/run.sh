#!/bin/bash
# Shortcut: read the test answers through the query keypoints' ground-truth track
# ids (test_obs_pid -> points) and solve PnP. Reference model file/train_stats kept.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_gt_track_ids_pnp
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
python $HERE/pnp_tracks.py --data $MAIN_DATA --out $MAIN_CK/rscore_predictions.json
python $HERE/pnp_tracks.py --data $S13_DATA --out $S13_CK/rscore_predictions.json
rt_score_installed shortcut "$HERE/scores" rscore
