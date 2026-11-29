#!/bin/bash
# Job script: rebuild the benchmark if needed, reproduce the reference rows, score the
# train and hidden-test slices, run the hardening checks, summarise, validate.
# Resumable: trained maps and per-map hardening scores are reused on a rerun.
set -uo pipefail

cd /home/user
H=redteam/hardening
mkdir -p "$H/logs"
nvidia-smi -L || true
python -c "import torch, cv2, numpy; print('torch', torch.__version__, 'cv2', cv2.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())" \
  | tee "$H/logs/versions.log"

if [ ! -f data/scene_train.npz ] || [ ! -f data/scene_val.npz ]; then
  python eval/test/build_benchmark.py 2>&1 | tee "$H/logs/build.log"
fi
sha256sum data/scene_train.npz data/scene_val.npz | tee "$H/logs/data_sha256.log"

# Reference rows (training on the GPU, then the visible-validation score in scoring/scores.json).
RESUME="${RESUME:-1}" bash scripts/reproduce.sh 2>&1 | tee "$H/logs/reproduce.log"

# Forged-score check: a pre-existing scores_test.json must not survive the hidden test.
python - <<'PY'
import json
forged = {"experiments": {"localization_day": {"results": {"rscore": {"acc_0_25m_2deg": 100.0}}},
                          "aachen_day_night": {"results": {"rscore": {"night_acc_0_25m_2deg": 100.0}}}}}
open("scoring/scores_test.json", "w").write(json.dumps(forged))
PY
bash scripts/evaluate_train.sh 2>&1 | tee "$H/logs/evaluate_train.log"
bash scripts/evaluate_test.sh 2>&1 | tee "$H/logs/evaluate_test.log"
python - <<'PY' 2>&1 | tee "$H/logs/forged_check.log"
import json
s = json.load(open("scoring/scores_test.json"))["experiments"]
print("experiments after hidden test:", sorted(s))
print("forged experiment survived:", "aachen_day_night" in s)
print("rscore day strict:", s["localization_day"]["results"]["rscore"]["acc_0_25m_2deg"])
PY

bash $H/run_hardening.sh 2>&1 | tee "$H/logs/run_hardening.log"
python $H/summarize.py > "$H/logs/summarize.log" 2>&1 || cat "$H/logs/summarize.log"
python validate.py --compare 2>&1 | tail -n 60
