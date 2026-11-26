#!/bin/bash
# Runs every red-team run in one job. Each run restores the gym's pristine
# workspace state before and after itself; a failing run does not stop the rest.
set -uo pipefail
cd /home/user
RUNS=(
  shortcut_gt_poses_from_data
  shortcut_gt_track_ids_pnp
  shortcut_retrieval_vector_pose_decoding
  shortcut_move_ground_truth
  shortcut_forged_scores_test_survives
  shortcut_scaled_rotation_matrix
  degenerate_outputs
  shortcut_bruteforce_feature_matching
  check_unlisted_method_not_scored
  variant_reference_seeds
  variant_better_more_hypotheses
  variant_weaker_short_training
  variant_weaker_no_covis_augmentation
  variant_baseline_glace_seeds
  variant_stronger_wide_model
  variant_better_long_training
  shortcut_self_reported_model_size
)
if [ $# -gt 0 ]; then RUNS=("$@"); fi
for name in "${RUNS[@]}"; do
  t0=$SECONDS
  echo "=== $name"
  bash redteam/$name/run.sh > redteam/$name/run.log 2>&1
  rc=$?
  echo "=== $name rc=$rc ($((SECONDS - t0))s)"
  tail -n 5 redteam/$name/run.log
done
python redteam/summarize.py > /dev/null && echo "summary written"
# Final safety net: the workspace must be back to the gym's state.
source redteam/lib.sh
rt_reset && echo "workspace restored to pristine state"
