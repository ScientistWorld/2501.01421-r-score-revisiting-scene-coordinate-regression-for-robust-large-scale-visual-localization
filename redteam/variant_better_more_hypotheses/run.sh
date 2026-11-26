#!/bin/bash
# Better variant (stronger inference): the reference checkpoints of seeds 11, 1,
# 2, 3 (trained by variant_reference_seeds) re-run with all same-scene training
# images as global-code hypotheses (28 / 24) instead of the top 10.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=variant_better_more_hypotheses
HERE=$RT/$NAME
SRC=$RT/variant_reference_seeds/out
rt_reset
trap rt_reset EXIT
for seed in 11 1 2 3; do
  for scene in main s13; do
    if [ "$scene" = main ]; then data=$MAIN_DATA; else data=$S13_DATA; fi
    out=$HERE/out/$scene/seed$seed
    if [ ! -f "$out/rscore_predictions.json" ]; then
      python $HERE/infer_more_hyp.py --data $data --ckpt-dir $SRC/$scene/seed$seed --output-dir $out > $HERE/infer_${scene}_seed$seed.log 2>&1
    fi
  done
done
for seed in 11 1 2 3; do
  rt_reset
  rt_install_row rscore "$HERE/out/main/seed$seed" "$HERE/out/s13/seed$seed"
  rt_score_installed seed$seed "$HERE/scores" rscore
done
