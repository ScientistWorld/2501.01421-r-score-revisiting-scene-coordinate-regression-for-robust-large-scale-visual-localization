#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after generation: < 5 MB
#
set -euo pipefail

cd /home/user

mkdir -p data data/downloads

if [ ! -e data/synthetic_localization_scene.npz ]; then
  python data/create_synthetic_scene.py --output data/synthetic_localization_scene.npz
fi

if [ ! -e data/synthetic_localization_scene_seed13.npz ]; then
  python data/create_synthetic_scene.py \
    --output data/synthetic_localization_scene_seed13.npz \
    --seed 13 \
    --train-per-region 24 \
    --test-per-region 10 \
    --points-per-region 160
fi
