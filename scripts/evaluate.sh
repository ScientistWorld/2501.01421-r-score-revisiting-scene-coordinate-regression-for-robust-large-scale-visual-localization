#!/bin/bash
# Standard evaluation: scores every method map (<maps_root>/<method>/map.pt,
# default checkpoints/) on the visible validation queries (data/scene_val.npz)
# and writes scoring/scores.json.  Uses only eval/ (never method/).
#
# Usage: bash scripts/evaluate.sh [maps_root]
set -euo pipefail

cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --maps-root "${1:-checkpoints}" --output scoring/scores.json
