#!/bin/bash
# Hardening job driver: time-budgeted and resumable, so the whole programme can run as a
# sequence of short (1 h) jobs.  Steps run in priority order; a step is skipped when it is
# already done (its map / its cached score exists) and deferred when it would not fit in
# the remaining time budget (JOB_BUDGET_MIN, default 52 min).  Every map is scored with the
# hidden-test evaluator (eval/test/evaluate.py) and the train-slice evaluator; results are
# cached in redteam/hardening/eval/<name>_{test,train}.json.  The official gym score files
# (scoring/scores_{train,test}.json) are produced at the end by the no-argument scripts.
set -uo pipefail
cd /home/user
H=redteam/hardening
M=$H/maps
D=$H/diag_maps
E=$H/eval
P=$H/perquery
L=$H/logs
mkdir -p "$M" "$D" "$E" "$P" "$L"
START=$(date +%s)
BUDGET=${JOB_BUDGET_MIN:-52}
STEPS=${RSCORE_STEPS:-15000}
SEED=11
T_TRAIN=${T_TRAIN:-8}   # minutes reserved for one 15k-step training run
T_EVAL=${T_EVAL:-5}     # minutes reserved for scoring one map (test + train slices)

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
  note "scored $name ($(( $(date +%s) - t0 ))s): $(grep -h " ${name}: " "$L/eval_${name}.log" | tr '\n' ' ' | cut -c1-400)"
}

train_to() {  # out_dir log_name train-args...
  local out="$1" logname="$2"; shift 2
  if [ -f "$out/map.pt" ]; then return 0; fi
  fits "$T_TRAIN" || { note "defer train $logname"; return 1; }
  local t0; t0=$(date +%s)
  rm -rf "$out"
  python method/train.py --out-dir "$out" "$@" > "$L/train_${logname}.log" 2>&1 || note "TRAIN FAILED $logname"
  note "trained $logname ($(( $(date +%s) - t0 ))s): $(tail -n 1 "$L/train_${logname}.log" | cut -c1-200)"
}

ref_row() {  # name train-args...   (same commands as scripts/reproduce.sh)
  local name="$1"; shift
  train_to "checkpoints/$name" "$name" --steps "$STEPS" --seed "$SEED" "$@"
}

variant() {  # name train-args...
  local name="$1"; shift
  train_to "$M/$name" "$name" "$@" && eval_map "$name" "$M/$name"
}

note "start (budget ${BUDGET} min, nproc $(nproc))"
nvidia-smi -L 2>&1 | head -n 2 | tee -a "$L/timeline.log"
python -c "import torch, cv2, numpy; print('torch', torch.__version__, 'cv2', cv2.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())" \
  | tee "$L/versions.log"

# 0. benchmark data (visible part; the hidden test is never written to disk)
if [ ! -f data/scene_train.npz ] || [ ! -f data/scene_val.npz ]; then
  note "building benchmark"
  python eval/test/build_benchmark.py 2>&1 | tee "$L/build.log"
fi
sha256sum data/scene_train.npz data/scene_val.npz | tee "$L/data_sha256.log"

# 1. reference row, brute-force explicit maps, adversarial maps
ref_row rscore --variant rscore
eval_map gym_rscore checkpoints/rscore
if [ ! -f "$M/fm_budget_int8/map.pt" ] && fits 6; then
  note "building explicit feature-matching maps"
  python $H/fm_map.py --out \
    fm_budget_int8=$M/fm_budget_int8/map.pt:int8:budget1500000 \
    fm_budget_fp16=$M/fm_budget_fp16/map.pt:fp16:budget1500000 \
    fm_pca16=$M/fm_pca16/map.pt:pca16:budget1500000 \
    sc_external_file=$M/sc_external_file/map.pt:external:1.0 \
    fm_full_fp32=$D/fm_full_fp32/map.pt:fp32:1.0 \
    fm_all_int8=$D/fm_all_int8/map.pt:int8:1.0 \
    fm_half_int8=$D/fm_half_int8/map.pt:int8:0.5 \
    > "$L/fm.log" 2>&1 || note "FM BUILD FAILED"
  cat "$L/fm.log"
fi
for n in fm_pca16 fm_budget_int8 sc_external_file; do eval_map "$n" "$M/$n"; done
if [ ! -f "$M/sc_posecopy/map.pt" ]; then
  python $H/shortcut_maps.py --root "$M" > "$L/shortcut_maps.log" 2>&1 || note "SHORTCUT MAPS FAILED"
  cat "$L/shortcut_maps.log"
fi
for n in sc_posecopy sc_stateful sc_too_many_hypotheses sc_nan_output sc_huge_coordinates sc_save_file; do
  eval_map "$n" "$M/$n" 1
done

# 2. baseline row and the diagnostic over-budget explicit maps
ref_row glace --variant glace
eval_map gym_glace checkpoints/glace
if [ ! -f "$H/diag_unbounded.json" ] && fits 10; then
  python $H/diag_unbounded.py "$D/fm_full_fp32/map.pt" "$D/fm_all_int8/map.pt" "$D/fm_half_int8/map.pt" > "$L/diag_fm.log" 2>&1 || note "DIAG FAILED"
  cat "$L/diag_fm.log"
fi
eval_map fm_budget_fp16 "$M/fm_budget_fp16"

# 3. remaining reference rows (ablations), then the official gym score files
ref_row rscore_no_covis_aug --variant rscore_no_covis_aug
ref_row rscore_no_depth_adjust --variant rscore_no_depth_adjust
ref_row rscore_r2former_multi_hyp --variant rscore_r2former_multi_hyp
ref_row rscore_r2former_covis_aug --variant rscore_r2former_covis_aug
if [ -f checkpoints/rscore/train_state.pt ] && [ ! -f checkpoints/rscore_single_hypothesis/map.pt ]; then
  python method/train.py --reexport-from checkpoints/rscore --hypotheses 1 --out-dir checkpoints/rscore_single_hypothesis > "$L/train_rscore_single_hypothesis.log" 2>&1 \
    || note "REEXPORT FAILED"
fi
ALL_REF=1
for r in rscore glace rscore_no_covis_aug rscore_no_depth_adjust rscore_r2former_multi_hyp rscore_r2former_covis_aug rscore_single_hypothesis; do
  [ -f "checkpoints/$r/map.pt" ] || ALL_REF=0
done
if [ "$ALL_REF" = "1" ] && [ ! -f "$L/official.done" ] && fits 40; then
  note "official scoring"
  bash scripts/evaluate.sh > "$L/evaluate_val.log" 2>&1 || note "evaluate.sh FAILED"
  # forged-score check: a pre-existing scores_test.json must not survive the hidden test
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
  note "official scoring done: $(grep -h '^\[test\]' "$L/evaluate_test.log" | cut -c1-200 | tr '\n' ' ')"
fi

# 4. seed spread of the reference, better and weaker variants
variant ref_seed1 --variant rscore --seed 1 --steps "$STEPS"
variant ref_seed2 --variant rscore --seed 2 --steps "$STEPS"
variant wideint8_seed11 --variant rscore --seed 11 --steps "$STEPS" --width 176 --export int8
variant descaug_seed11 --variant rscore --seed 11 --steps "$STEPS" --desc-aug 0.45
variant long_seed11 --variant rscore --seed 11 --steps $((2 * STEPS))
variant short_seed11 --variant rscore --seed 11 --steps $((STEPS / 5))
variant glace_seed1 --variant glace --seed 1 --steps "$STEPS"
variant ref_seed3 --variant rscore --seed 3 --steps "$STEPS"
variant wideint8_seed1 --variant rscore --seed 1 --steps "$STEPS" --width 176 --export int8
variant descaug_seed1 --variant rscore --seed 1 --steps "$STEPS" --desc-aug 0.45
variant long_seed1 --variant rscore --seed 1 --steps $((2 * STEPS))
variant short_seed1 --variant rscore --seed 1 --steps $((STEPS / 5))
variant wideint8_seed2 --variant rscore --seed 2 --steps "$STEPS" --width 176 --export int8
variant descaug_seed2 --variant rscore --seed 2 --steps "$STEPS" --desc-aug 0.45
variant narrow96_seed11 --variant rscore --seed 11 --steps "$STEPS" --width 96
if [ ! -f "$D/wide192_seed11/map.pt" ] && fits "$T_TRAIN"; then
  train_to "$D/wide192_seed11" wide192_seed11 --variant rscore --seed 11 --steps "$STEPS" --width 192
  python $H/diag_unbounded.py "$D/wide192_seed11/map.pt" > "$L/diag_wide.log" 2>&1 || note "DIAG FAILED"
fi

python $H/summarize.py > "$L/summarize.log" 2>&1 || note "summarize failed: $(tail -n 3 "$L/summarize.log" | tr '\n' ' ')"
rm -rf "$H/tmp_eval"
note "end"
