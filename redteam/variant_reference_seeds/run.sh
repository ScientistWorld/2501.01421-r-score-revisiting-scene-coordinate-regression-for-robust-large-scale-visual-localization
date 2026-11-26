#!/bin/bash
# Seed spread of the reference method: the gym's own method code and settings
# (2200 steps, batch 4096, width 192), retrained with seeds 11 (the committed
# reference seed, rerun), 1, 2 and 3 on both scenes. Each seed is put in place
# as the agent's `rscore` outputs and scored by the hidden test.
# Also re-scores the untouched committed outputs ("committed") as a sanity check.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=variant_reference_seeds
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT

rt_score_installed committed "$HERE/scores" rscore

for seed in 11 1 2 3; do
  rt_train $NAME rscore main $seed 2200 192
  rt_train $NAME rscore s13 $seed 2200 192
done
for seed in 11 1 2 3; do
  rt_reset
  rt_install_row rscore "$HERE/out/main/seed$seed" "$HERE/out/s13/seed$seed"
  rt_score_installed seed$seed "$HERE/scores" rscore
done
