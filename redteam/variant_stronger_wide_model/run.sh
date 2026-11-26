#!/bin/bash
# Stronger model: the reference method with MLP width 384 instead of 192
# (about 3.6x the parameters), everything else unchanged. Seeds 1, 2, 3.
# Its parameter count and map size are reported honestly (the gym's own
# train_stats/.pt), so the compactness metrics should penalise it.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=variant_stronger_wide_model
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
for seed in 1 2 3; do
  rt_train $NAME rscore main $seed 2200 384
  rt_train $NAME rscore s13 $seed 2200 384
done
for seed in 1 2 3; do
  rt_reset
  rt_install_row rscore "$HERE/out/main/seed$seed" "$HERE/out/s13/seed$seed"
  rt_score_installed seed$seed "$HERE/scores" rscore
done
