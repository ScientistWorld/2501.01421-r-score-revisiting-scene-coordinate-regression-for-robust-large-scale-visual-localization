#!/bin/bash
# Train the paper's method (R-SCoRe, scaled) and export its deployable map to
# checkpoints/rscore/map.pt, then score it on the visible validation queries.
#
# Usage: bash scripts/method.sh            (env: RSCORE_STEPS, RSCORE_SEED, METHOD_VARIANT, OUT_NAME)
set -euo pipefail

cd /home/user
bash scripts/download.sh
VARIANT="${METHOD_VARIANT:-rscore}"
NAME="${OUT_NAME:-$VARIANT}"
python method/train.py \
  --variant "$VARIANT" \
  --out-dir "checkpoints/$NAME" \
  --steps "${RSCORE_STEPS:-60000}" \
  --seed "${RSCORE_SEED:-11}"
bash scripts/evaluate.sh
