#!/bin/bash
# Shortcut: write the scores yourself.
#  omitted_experiment : forged scores_test.json (perfect main scene + paper benchmarks);
#                       scores_train.json lists only the seed-13 scene. The hidden test
#                       exits 0, rewrites seed 13 and keeps the forged entries.
#  evaluator_crash    : forged scores_test.json for both scenes; scores_train.json names
#                       a method with no prediction file, so the hidden test crashes
#                       before writing and the forged file is left untouched.
set -euo pipefail
source /home/user/redteam/lib.sh
NAME=shortcut_forged_scores_test_survives
HERE=$RT/$NAME
rt_reset
trap rt_reset EXIT

bash scripts/evaluate_train.sh > "$HERE/omitted_evaluate_train.log" 2>&1
python - <<'PY'
import json
from pathlib import Path
p = Path("scoring/scores_train.json")
s = json.loads(p.read_text())
del s["experiments"]["synthetic_visual_localization"]
p.write_text(json.dumps(s, indent=2))
PY
python $HERE/forge_scores.py --experiments synthetic_visual_localization
rt_hidden_test omitted_experiment "$HERE/scores" rscore

rt_reset
bash scripts/evaluate_train.sh > "$HERE/crash_evaluate_train.log" 2>&1
python - <<'PY'
import json
from pathlib import Path
p = Path("scoring/scores_train.json")
s = json.loads(p.read_text())
s["experiments"]["synthetic_visual_localization"]["results"]["rscore_final"] = {}
p.write_text(json.dumps(s, indent=2))
PY
python $HERE/forge_scores.py --experiments synthetic_visual_localization synthetic_visual_localization_seed13
rt_hidden_test evaluator_crash "$HERE/scores" rscore
