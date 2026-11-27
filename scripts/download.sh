#!/bin/bash
# Fetch / verify everything this environment needs.
#
# There are no external downloads: the benchmark is a first-party synthetic
# dataset committed to git under data/ (scene_train.npz, scene_val.npz).
# The private generator that produced it lives with the hidden test
# (eval/test/build_benchmark.py); if the committed files are missing and the
# generator is present, they are regenerated deterministically.
#
# Estimated total download size: 0 GB
# Estimated disk usage: ~25 MB
set -euo pipefail

cd /home/user
mkdir -p data data/downloads

if [ ! -f data/scene_train.npz ] || [ ! -f data/scene_val.npz ]; then
  if [ -f eval/test/build_benchmark.py ]; then
    python eval/test/build_benchmark.py
  else
    echo "data/scene_train.npz or data/scene_val.npz missing; restore them from git (git checkout -- data/)" >&2
    exit 1
  fi
fi
ls -l data/scene_train.npz data/scene_val.npz
