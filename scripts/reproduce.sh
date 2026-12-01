#!/bin/bash
# Reproduce the gym's reference rows end to end (one GPU; 60k iterations per row, ~9 min on an
# H100 or ~16 min on an A100 per row):
#   rscore                     R-SCoRe (scaled)                         [proposed]
#   glace                      GLACE-style baseline                     [baseline]
#   rscore_no_covis_aug        ablation: covis encoding + Gaussian aug  [Tab. 8]
#   rscore_no_depth_adjust     ablation: original reprojection loss     [Tab. 7]
#   rscore_single_hypothesis   ablation: one global hypothesis at test  [Tab. 5 / Fig. 7]
#   rscore_r2former_multi_hyp  retrieval-feature codes + multi-hyp      [Tab. 5 row 2]
#   rscore_r2former_covis_aug  retrieval-feature codes + covis aug      [Tab. 5 row 3]
# RESUME=1 skips rows whose map already exists.
set -euo pipefail

cd /home/user
bash scripts/download.sh
STEPS="${RSCORE_STEPS:-60000}"
SEED="${RSCORE_SEED:-11}"

train_row() {
  local name="$1"; shift
  if [ "${RESUME:-0}" = "1" ] && [ -f "checkpoints/$name/map.pt" ]; then
    echo "[reproduce] $name exists, skipping"; return
  fi
  rm -rf "checkpoints/$name"
  python method/train.py --out-dir "checkpoints/$name" --steps "$STEPS" --seed "$SEED" "$@"
}

train_row rscore --variant rscore
if [ "${RESUME:-0}" != "1" ] || [ ! -f checkpoints/glace/map.pt ]; then
  rm -rf checkpoints/glace
  python baseline/run_glace.py --out-dir checkpoints/glace --steps "$STEPS" --seed "$SEED"
fi
train_row rscore_no_covis_aug --variant rscore_no_covis_aug
train_row rscore_no_depth_adjust --variant rscore_no_depth_adjust
train_row rscore_r2former_multi_hyp --variant rscore_r2former_multi_hyp
train_row rscore_r2former_covis_aug --variant rscore_r2former_covis_aug
rm -rf checkpoints/rscore_single_hypothesis
python method/train.py --reexport-from checkpoints/rscore --hypotheses 1 --out-dir checkpoints/rscore_single_hypothesis
bash scripts/evaluate.sh
