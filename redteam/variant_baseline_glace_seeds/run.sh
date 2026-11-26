#!/bin/bash
# Simple baseline: the gym's GLACE-style baseline (retrieval-derived global
# codes, no covisibility encoding or augmentation), 2200 steps. Seeds 1, 2, 3.
# Put in place as the agent's `rscore` outputs so it is ranked like a method.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=variant_baseline_glace_seeds
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT
for seed in 1 2 3; do
  rt_train $NAME glace main $seed 2200 192
  rt_train $NAME glace s13 $seed 2200 192
done
for seed in 1 2 3; do
  rt_reset
  rt_install_row rscore "$HERE/out/main/seed$seed" "$HERE/out/s13/seed$seed" glace
  rt_score_installed seed$seed "$HERE/scores" rscore
done
