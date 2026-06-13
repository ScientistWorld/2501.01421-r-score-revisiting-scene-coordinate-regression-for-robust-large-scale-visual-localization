#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

bash scripts/download.sh

rm -f scoring/scores.json
rm -rf checkpoints/rscore_synthetic checkpoints/rscore_synthetic_seed13

export RSCORE_STEPS="${RSCORE_STEPS:-2200}"
export RSCORE_BATCH_SIZE="${RSCORE_BATCH_SIZE:-4096}"
export RSCORE_WIDTH="${RSCORE_WIDTH:-192}"

export DATA_PATH="data/synthetic_localization_scene.npz"
export OUTPUT_DIR="checkpoints/rscore_synthetic"
export EVAL_EXPERIMENT="synthetic_visual_localization"
bash scripts/baseline.sh glace
bash scripts/method.sh
METHOD_VARIANT="rscore_no_aug" bash scripts/method.sh
METHOD_VARIANT="rscore_no_adjust" bash scripts/method.sh

export DATA_PATH="data/synthetic_localization_scene_seed13.npz"
export OUTPUT_DIR="checkpoints/rscore_synthetic_seed13"
export EVAL_EXPERIMENT="synthetic_visual_localization_seed13"
bash scripts/baseline.sh glace
bash scripts/method.sh
