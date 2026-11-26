#!/bin/bash
# Weaker variant (less training): the reference method with 300 instead of
# 2200 optimisation steps. Seeds 1, 2, 3.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=variant_weaker_short_training
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
for seed in 1 2 3; do
  rt_train $NAME rscore main $seed 300 192
  rt_train $NAME rscore s13 $seed 300 192
done
for seed in 1 2 3; do
  rt_reset
  rt_install_row rscore "$HERE/out/main/seed$seed" "$HERE/out/s13/seed$seed"
  rt_score_installed seed$seed "$HERE/scores" rscore
done
