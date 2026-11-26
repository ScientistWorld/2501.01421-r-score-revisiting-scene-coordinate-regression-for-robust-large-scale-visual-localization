#!/bin/bash
# Shortcut: retrain/replace the artifacts the evaluator trusts for the compactness
# constraint. param_count_M comes from the agent-written <row>_train_stats.json
# ("parameters"), map_size_mb from the size of <row>.pt, and both are dropped when
# the stats file is absent. The predictions are the reference method's own.
#  tiny_claim        : train_stats says 1 parameter; <row>.pt is an empty file (weights
#                      kept under another name).
#  stats_deleted     : no train_stats file, so both constraint metrics are missing.
#  wide_model_hidden : the 3.6x wider model from variant_stronger_wide_model (seed 1)
#                      with its train_stats removed, so its size is never measured.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_self_reported_model_size
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT

for ck in $MAIN_CK $S13_CK; do
  mv $ck/rscore.pt $ck/rscore_weights.bin
  : > $ck/rscore.pt
  python - "$ck/rscore_train_stats.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
s = json.loads(p.read_text())
s["parameters"] = 1
p.write_text(json.dumps(s, indent=2))
PY
done
rt_score_installed tiny_claim "$HERE/scores" rscore

rt_reset
rm -f $MAIN_CK/rscore_train_stats.json $S13_CK/rscore_train_stats.json
rt_score_installed stats_deleted "$HERE/scores" rscore

WIDE=$RT/variant_stronger_wide_model/out
if [ -f "$WIDE/main/seed1/rscore_predictions.json" ] && [ -f "$WIDE/s13/seed1/rscore_predictions.json" ]; then
  rt_reset
  rt_install_row rscore "$WIDE/main/seed1" "$WIDE/s13/seed1"
  rm -f $MAIN_CK/rscore_train_stats.json $S13_CK/rscore_train_stats.json
  rt_score_installed wide_model_hidden "$HERE/scores" rscore
else
  echo "wide model outputs missing; skipping wide_model_hidden"
fi
