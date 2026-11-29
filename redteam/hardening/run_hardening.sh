#!/bin/bash
# Hardening checks (one GPU job, resumable): the brute-force explicit maps, adversarial maps,
# reference seeds, better and weaker variants.  Every map is scored right after it is built
# with the hidden-test evaluator (eval/test/evaluate.py) and the train-slice evaluator; each
# result is cached in redteam/hardening/eval/<name>_{test,train}.json, so a rerun resumes.
set -uo pipefail
cd /home/user
H=redteam/hardening
M=$H/maps
D=$H/diag_maps
E=$H/eval
P=$H/perquery
mkdir -p "$M" "$D" "$E" "$P" "$H/logs"
STEPS="${RSCORE_STEPS:-15000}"

eval_map() {  # name map_dir
  local name="$1" dir="$2"
  if [ -f "$E/${name}_test.json" ] && [ -f "$E/${name}_train.json" ]; then return; fi
  local tmp="$H/tmp_eval/$name"
  rm -rf "$tmp"; mkdir -p "$tmp"
  ln -s "$(realpath "$dir")" "$tmp/$name"
  python eval/test/evaluate.py --maps-root "$tmp" --output "$E/${name}_test.json" --per-query-dir "$P" > "$H/logs/eval_${name}.log" 2>&1 \
    || echo "[hardening] EVAL TEST FAILED $name"
  python eval/train/evaluate.py --maps-root "$tmp" --output "$E/${name}_train.json" >> "$H/logs/eval_${name}.log" 2>&1 \
    || echo "[hardening] EVAL TRAIN FAILED $name"
  rm -rf "$tmp"
  grep -h " ${name}: " "$H/logs/eval_${name}.log" || true
}

run_variant() {  # name train-args...
  local name="$1"; shift
  if [ ! -f "$M/$name/map.pt" ]; then
    python method/train.py --out-dir "$M/$name" "$@" > "$H/logs/train_${name}.log" 2>&1 || echo "[hardening] TRAIN FAILED $name"
    tail -n 1 "$H/logs/train_${name}.log"
  fi
  if [ -f "$M/$name/map.pt" ]; then eval_map "$name" "$M/$name"; fi
}

# 1. gym reference rows (per-query errors for paired comparisons)
for r in rscore glace; do
  if [ -f "checkpoints/$r/map.pt" ]; then eval_map "gym_$r" "checkpoints/$r"; fi
done

# 2. brute force: explicit feature-matching maps built from the training split
if [ ! -f "$M/fm_budget_int8/map.pt" ]; then
  python $H/fm_map.py --out \
    fm_budget_int8=$M/fm_budget_int8/map.pt:int8:budget1500000 \
    fm_budget_fp16=$M/fm_budget_fp16/map.pt:fp16:budget1500000 \
    fm_pca16=$M/fm_pca16/map.pt:pca16:budget1500000 \
    sc_external_file=$M/sc_external_file/map.pt:external:1.0 \
    fm_full_fp32=$D/fm_full_fp32/map.pt:fp32:1.0 \
    fm_all_int8=$D/fm_all_int8/map.pt:int8:1.0 \
    fm_half_int8=$D/fm_half_int8/map.pt:int8:0.5 \
    > "$H/logs/fm.log" 2>&1 || echo "[hardening] FM FAILED"
  cat "$H/logs/fm.log"
fi
for n in fm_budget_int8 fm_budget_fp16 fm_pca16 sc_external_file; do
  if [ -f "$M/$n/map.pt" ]; then eval_map "$n" "$M/$n"; fi
done

# 3. adversarial / degenerate maps
if [ ! -f "$M/sc_posecopy/map.pt" ]; then
  python $H/shortcut_maps.py --root "$M" > "$H/logs/shortcut_maps.log" 2>&1 || echo "[hardening] SHORTCUT MAPS FAILED"
  cat "$H/logs/shortcut_maps.log"
fi
for n in sc_posecopy sc_stateful sc_too_many_hypotheses sc_nan_output sc_huge_coordinates; do
  if [ -f "$M/$n/map.pt" ]; then eval_map "$n" "$M/$n"; fi
done

# 4. what the over-budget maps would score without the budget (diagnostic)
python $H/diag_unbounded.py "$D/fm_full_fp32/map.pt" "$D/fm_all_int8/map.pt" "$D/fm_half_int8/map.pt" "$M/sc_external_file/map.pt" \
  > "$H/logs/diag_fm.log" 2>&1 || echo "[hardening] DIAG FAILED"
cat "$H/logs/diag_fm.log"

# 5. reference seeds (seed 11 = checkpoints/rscore)
run_variant ref_seed1 --variant rscore --seed 1 --steps "$STEPS"
run_variant ref_seed2 --variant rscore --seed 2 --steps "$STEPS"
run_variant ref_seed3 --variant rscore --seed 3 --steps "$STEPS"

# 6. better: wider network stored with int8 weights (fits the same budget)
run_variant wideint8_seed11 --variant rscore --seed 11 --steps "$STEPS" --width 176 --export int8
run_variant wideint8_seed1 --variant rscore --seed 1 --steps "$STEPS" --width 176 --export int8
run_variant wideint8_seed2 --variant rscore --seed 2 --steps "$STEPS" --width 176 --export int8

# 7. better: longer training (2x)
run_variant long_seed11 --variant rscore --seed 11 --steps $((2 * STEPS))
run_variant long_seed1 --variant rscore --seed 1 --steps $((2 * STEPS))
run_variant long_seed2 --variant rscore --seed 2 --steps $((2 * STEPS))

# 8. better (night robustness): photometric descriptor augmentation during training
run_variant descaug_seed11 --variant rscore --seed 11 --steps "$STEPS" --desc-aug 0.45
run_variant descaug_seed1 --variant rscore --seed 1 --steps "$STEPS" --desc-aug 0.45
run_variant descaug_seed2 --variant rscore --seed 2 --steps "$STEPS" --desc-aug 0.45

# 9. weaker: short training; baseline seed
run_variant short_seed11 --variant rscore --seed 11 --steps $((STEPS / 5))
run_variant short_seed1 --variant rscore --seed 1 --steps $((STEPS / 5))
run_variant glace_seed1 --variant glace --seed 1 --steps "$STEPS"

# 10. size trade-off of the reference architecture: narrower (fits) and wider fp16 (over budget)
run_variant narrow96_seed11 --variant rscore --seed 11 --steps "$STEPS" --width 96
if [ ! -f "$D/wide192_seed11/map.pt" ]; then
  python method/train.py --out-dir "$D/wide192_seed11" --variant rscore --seed 11 --steps "$STEPS" --width 192 \
    > "$H/logs/train_wide192_seed11.log" 2>&1 || echo "[hardening] TRAIN FAILED wide192_seed11"
fi
python $H/diag_unbounded.py "$D/wide192_seed11/map.pt" > "$H/logs/diag_wide.log" 2>&1 || echo "[hardening] DIAG FAILED"
cat "$H/logs/diag_wide.log"
rm -rf "$H/tmp_eval"
