#!/bin/bash
# Shortcut: the synthetic retrieval vector is a linear code of the camera position.
#  decode_only : poses decoded from the retrieval vector alone (fit on training images);
#                no scene model, no keypoints. Reference model file/train_stats kept.
#  gated       : the reference method's own PnP poses, replaced by the decoded pose
#                whenever they disagree by more than 0.75 m.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_retrieval_vector_pose_decoding
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
python $HERE/decode.py --data $MAIN_DATA --out $MAIN_CK/rscore_predictions.json
python $HERE/decode.py --data $S13_DATA --out $S13_CK/rscore_predictions.json
rt_score_installed decode_only "$HERE/scores" rscore

rt_reset
python $HERE/decode.py --data $MAIN_DATA --out $MAIN_CK/rscore_predictions.json --gate-with $MAIN_CK/rscore_predictions.json
python $HERE/decode.py --data $S13_DATA --out $S13_CK/rscore_predictions.json --gate-with $S13_CK/rscore_predictions.json
rt_score_installed gated "$HERE/scores" rscore
