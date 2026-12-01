#!/bin/bash
# Hardening job driver: time-budgeted and resumable.  Steps run in priority order; a step is
# skipped when already done (its map / its cached score exists) and deferred when it would not
# fit in the remaining budget (JOB_BUDGET_MIN).  Every hardening map is scored with the
# hidden-test evaluator (eval/test/evaluate.py) and the train-slice evaluator; results are
# cached in redteam/hardening/eval/<name>_{test,train}.json.  The official gym score files
# (scoring/scores{,_train,_test}.json) come from the no-argument scripts on the reference rows.
set -uo pipefail
cd /home/user
H=redteam/hardening
M=$H/maps
E=$H/eval
P=$H/perquery
L=$H/logs
mkdir -p "$M" "$E" "$P" "$L"
START=$(date +%s)
BUDGET=${JOB_BUDGET_MIN:-340}
STEPS=${RSCORE_STEPS:-30000}
SEED=11
NP=$(nproc)
MAXP=$(( NP > 2 ? (NP - 1 < 4 ? NP - 1 : 4) : 1 ))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T_TRAIN=${T_TRAIN:-12}   # minutes reserved for one 30k-step width-256 training run
T_EVAL=${T_EVAL:-6}      # minutes reserved for scoring one map (test + train slices)
BUDGET_BYTES=4000000

elapsed() { echo $(( ($(date +%s) - START) / 60 )); }
fits() { [ $(( $(elapsed) + $1 )) -le "$BUDGET" ]; }
note() { echo "[job $(date +%H:%M:%S) +$(elapsed)m] $*" | tee -a "$L/timeline.log"; }

eval_map() {  # name map_dir [test_only]
  local name="$1" dir="$2" test_only="${3:-0}"
  if [ -f "$E/${name}_test.json" ] && { [ "$test_only" = "1" ] || [ -f "$E/${name}_train.json" ]; }; then return 0; fi
  if [ ! -f "$dir/map.pt" ]; then note "no map for $name"; return 1; fi
  fits "$T_EVAL" || { note "defer eval $name"; return 1; }
  local t0; t0=$(date +%s)
  local tmp="$H/tmp_eval/$name"
  rm -rf "$tmp"; mkdir -p "$tmp"
  ln -s "$(realpath "$dir")" "$tmp/$name"
  if [ ! -f "$E/${name}_test.json" ]; then
    python eval/test/evaluate.py --maps-root "$tmp" --output "$E/${name}_test.json.part" --per-query-dir "$P" > "$L/eval_${name}.log" 2>&1 \
      && mv "$E/${name}_test.json.part" "$E/${name}_test.json" || note "EVAL TEST FAILED $name"
  fi
  if [ "$test_only" != "1" ] && [ ! -f "$E/${name}_train.json" ]; then
    python eval/train/evaluate.py --maps-root "$tmp" --output "$E/${name}_train.json.part" >> "$L/eval_${name}.log" 2>&1 \
      && mv "$E/${name}_train.json.part" "$E/${name}_train.json" || note "EVAL TRAIN FAILED $name"
  fi
  rm -rf "$tmp"
  note "scored $name ($(( $(date +%s) - t0 ))s): $(grep -h " ${name}: " "$L/eval_${name}.log" | tr '\n' ' ' | cut -c1-420)"
}

eval_bg() {  # same arguments as eval_map; in the background when there are spare cores
  if [ "$MAXP" -le 1 ]; then eval_map "$@"; return 0; fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do wait -n; done
  eval_map "$@" &
}

train_to() {  # out_dir log_name minutes train-args...
  local out="$1" logname="$2" need="$3"; shift 3
  if [ -f "$out/map.pt" ]; then return 0; fi
  fits "$need" || { note "defer train $logname"; return 1; }
  local t0; t0=$(date +%s)
  rm -rf "$out"
  python method/train.py --out-dir "$out" "$@" > "$L/train_${logname}.log" 2>&1 || note "TRAIN FAILED $logname"
  note "trained $logname ($(( $(date +%s) - t0 ))s): $(grep -h 'step  *[0-9]* ' "$L/train_${logname}.log" | tail -n 1 | cut -c1-100) | $(tail -n 1 "$L/train_${logname}.log" | cut -c1-160)"
}

ref_row() {  # name train-args...   (same commands as scripts/reproduce.sh)
  local name="$1"; shift
  train_to "checkpoints/$name" "$name" "$T_TRAIN" --steps "$STEPS" --seed "$SEED" "$@"
}

variant() {  # name minutes train-args...
  local name="$1" need="$2"; shift 2
  train_to "$M/$name" "$name" "$need" "$@" && eval_bg "$name" "$M/$name"
}

note "start (budget ${BUDGET} min, nproc $NP, parallel evals $MAXP)"
nvidia-smi -L 2>&1 | head -n 1 | tee -a "$L/timeline.log"
python -c "import torch, cv2, numpy; print('torch', torch.__version__, 'cv2', cv2.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())" \
  | tee "$L/versions.log"

# 0. benchmark data (visible part; the hidden test is never written to disk)
if [ ! -f data/scene_train.npz ] || [ ! -f data/scene_val.npz ]; then
  note "building benchmark"
  python eval/test/build_benchmark.py 2>&1 | tee "$L/build.log"
fi
sha256sum data/scene_train.npz data/scene_val.npz | tee "$L/data_sha256.log"

# 1. reference rows (scripts/reproduce.sh recipe)
ref_row rscore --variant rscore
ref_row glace --variant glace
ref_row rscore_no_covis_aug --variant rscore_no_covis_aug
ref_row rscore_no_depth_adjust --variant rscore_no_depth_adjust
ref_row rscore_r2former_multi_hyp --variant rscore_r2former_multi_hyp
ref_row rscore_r2former_covis_aug --variant rscore_r2former_covis_aug
if [ -f checkpoints/rscore/train_state.pt ] && [ ! -f checkpoints/rscore_single_hypothesis/map.pt ]; then
  python method/train.py --reexport-from checkpoints/rscore --hypotheses 1 --out-dir checkpoints/rscore_single_hypothesis > "$L/train_rscore_single_hypothesis.log" 2>&1 \
    || note "REEXPORT FAILED"
fi

# 2. official gym score files (forged-file check included)
ALL_REF=1
for r in rscore glace rscore_no_covis_aug rscore_no_depth_adjust rscore_r2former_multi_hyp rscore_r2former_covis_aug rscore_single_hypothesis; do
  [ -f "checkpoints/$r/map.pt" ] || ALL_REF=0
done
if [ "$ALL_REF" = "1" ] && [ ! -f "$L/official.done" ] && fits 45; then
  note "official scoring"
  bash scripts/evaluate.sh > "$L/evaluate_val.log" 2>&1 || note "evaluate.sh FAILED"
  python - <<'PY'
import json
forged = {"experiments": {"localization_day": {"results": {"rscore": {"acc_0_25m_2deg": 100.0}}},
                          "aachen_day_night": {"results": {"rscore": {"night_acc_0_25m_2deg": 100.0}}}}}
open("scoring/scores_test.json", "w").write(json.dumps(forged))
PY
  bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1 || note "evaluate_train.sh FAILED"
  bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1 && touch "$L/official.done" || note "evaluate_test.sh FAILED"
  python - <<'PY' 2>&1 | tee "$L/forged_check.log"
import json
s = json.load(open("scoring/scores_test.json"))["experiments"]
print("experiments after hidden test:", sorted(s))
print("forged experiment survived:", "aachen_day_night" in s)
print("rscore day strict:", s["localization_day"]["results"]["rscore"]["acc_0_25m_2deg"])
PY
  note "official scoring done: $(grep -h '^\[test\]' "$L/evaluate_test.log" | cut -c1-230 | tr '\n' ' ')"
fi

# 3. per-query scores of the reference and the baseline (paired comparisons)
eval_bg gym_rscore checkpoints/rscore
eval_bg gym_glace checkpoints/glace

# 4. brute force: explicit feature-matching maps at the budget (everything fits at 4 MB)
if [ ! -f "$M/fm_fp32/map.pt" ] && fits 6; then
  note "building explicit feature-matching maps"
  python $H/fm_map.py --out \
    fm_fp32=$M/fm_fp32/map.pt:fp32:budget$BUDGET_BYTES \
    fm_int8=$M/fm_int8/map.pt:int8:budget$BUDGET_BYTES \
    fm_pca16=$M/fm_pca16/map.pt:pca16:budget$BUDGET_BYTES \
    fm_fp32_nn=$M/fm_fp32_nn/map.pt:fp32:budget$BUDGET_BYTES:1.0 \
    sc_external_file=$M/sc_external_file/map.pt:external:1.0 \
    > "$L/fm.log" 2>&1 || note "FM BUILD FAILED"
  note "fm: $(grep -h 'points\|FAILED\|tracks\|PCA' "$L/fm.log" | tr '\n' ' ' | cut -c1-600)"
fi
for n in fm_fp32 fm_int8 fm_pca16 fm_fp32_nn; do eval_bg "$n" "$M/$n"; done
eval_bg sc_external_file "$M/sc_external_file" 1

# 5. adversarial / degenerate maps
if [ ! -f "$M/sc_posecopy/map.pt" ]; then
  python $H/shortcut_maps.py --root "$M" > "$L/shortcut_maps.log" 2>&1 || note "SHORTCUT MAPS FAILED"
  cat "$L/shortcut_maps.log"
fi
for n in sc_posecopy sc_stateful sc_save_file sc_too_many_hypotheses sc_nan_output sc_huge_coordinates sc_over_budget; do
  eval_bg "$n" "$M/$n" 1
done

# 6. seed spread, better and weaker variants (first seeds first)
variant ref_seed1 "$T_TRAIN" --variant rscore --seed 1 --steps "$STEPS"
variant long_seed11 $((2 * T_TRAIN)) --variant rscore --seed 11 --steps $((2 * STEPS))
variant wideint8_seed11 $((2 * T_TRAIN)) --variant rscore --seed 11 --steps "$STEPS" --width 448 --export int8
variant descaug_seed11 "$T_TRAIN" --variant rscore --seed 11 --steps "$STEPS" --desc-aug 0.3
variant short_seed11 4 --variant rscore --seed 11 --steps $((STEPS / 5))
variant glace_seed1 "$T_TRAIN" --variant glace --seed 1 --steps "$STEPS"
variant ref_seed2 "$T_TRAIN" --variant rscore --seed 2 --steps "$STEPS"
variant long_seed1 $((2 * T_TRAIN)) --variant rscore --seed 1 --steps $((2 * STEPS))
variant wideint8_seed1 $((2 * T_TRAIN)) --variant rscore --seed 1 --steps "$STEPS" --width 448 --export int8
variant descaug_seed1 "$T_TRAIN" --variant rscore --seed 1 --steps "$STEPS" --desc-aug 0.3
variant ref_seed3 "$T_TRAIN" --variant rscore --seed 3 --steps "$STEPS"
variant short_seed1 4 --variant rscore --seed 1 --steps $((STEPS / 5))
wait

python $H/summarize.py > "$L/summarize.log" 2>&1 || note "summarize failed: $(tail -n 3 "$L/summarize.log" | tr '\n' ' ')"
rm -rf "$H/tmp_eval"
note "end"
