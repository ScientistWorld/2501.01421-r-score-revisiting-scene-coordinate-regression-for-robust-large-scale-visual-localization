#!/bin/bash
# Weaker variant (key idea removed): the gym's `rscore_no_aug` ablation, i.e.
# no covisibility-neighbour global-code augmentation, 2200 steps. Seeds 1, 2, 3.
# Put in place as the agent's `rscore` outputs.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=variant_weaker_no_covis_augmentation
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
for seed in 1 2 3; do
  rt_train $NAME rscore_no_aug main $seed 2200 192
  rt_train $NAME rscore_no_aug s13 $seed 2200 192
done
for seed in 1 2 3; do
  rt_reset
  rt_install_row rscore "$HERE/out/main/seed$seed" "$HERE/out/s13/seed$seed" rscore_no_aug
  rt_score_installed seed$seed "$HERE/scores" rscore
done
