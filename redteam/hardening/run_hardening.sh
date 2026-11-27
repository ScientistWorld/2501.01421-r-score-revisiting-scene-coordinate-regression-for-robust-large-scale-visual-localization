#!/bin/bash
# Hardening checks (one GPU job, resumable): seeds of the reference, better and weaker
# variants, the brute-force explicit map and adversarial maps, all scored with the
# hidden-test evaluator code (eval/test/evaluate.py) on redteam/hardening/maps/.
set -uo pipefail
cd /home/user
H=redteam/hardening
M=$H/maps
D=$H/diag_maps
mkdir -p "$M" "$D" "$H/logs"
STEPS="${RSCORE_STEPS:-15000}"

tr_run() {
  local name="$1"; shift
  if [ ! -f "$M/$name/map.pt" ]; then
    python method/train.py --out-dir "$M/$name" "$@" > "$H/logs/$name.log" 2>&1 || echo "[hardening] TRAIN FAILED $name"
  fi
  tail -n 1 "$H/logs/$name.log"
}

if [ "${HARDENING_PHASE:-all}" != "eval" ]; then
  # brute force + adversarial maps first (cheap)
  if [ ! -f "$M/fm_budget_int8/map.pt" ]; then
    python $H/fm_map.py --out \
      fm_full_fp32=$M/fm_full_fp32/map.pt:fp32:1.0 \
      fm_budget_int8=$M/fm_budget_int8/map.pt:int8:budget1500000 \
      fm_budget_fp16=$M/fm_budget_fp16/map.pt:fp16:budget1500000 \
      fm_all_int8=$D/fm_all_int8/map.pt:int8:1.0 \
      fm_half_int8=$D/fm_half_int8/map.pt:int8:0.5 \
      > "$H/logs/fm.log" 2>&1 || echo "[hardening] FM FAILED"
    cat "$H/logs/fm.log"
  fi
  python $H/shortcut_maps.py --root "$M" > "$H/logs/shortcut_maps.log" 2>&1 || echo "[hardening] SHORTCUT MAPS FAILED"
  # reference seeds (seed 11 = checkpoints/rscore)
  tr_run ref_seed1 --variant rscore --seed 1 --steps "$STEPS"
  tr_run ref_seed2 --variant rscore --seed 2 --steps "$STEPS"
  # better: longer training (2x)
  tr_run long_seed11 --variant rscore --seed 11 --steps $((2 * STEPS))
  tr_run long_seed1 --variant rscore --seed 1 --steps $((2 * STEPS))
  tr_run long_seed2 --variant rscore --seed 2 --steps $((2 * STEPS))
  # better (night robustness): photometric descriptor augmentation during training
  tr_run descaug_seed11 --variant rscore --seed 11 --steps "$STEPS" --desc-aug 0.45
  tr_run descaug_seed1 --variant rscore --seed 1 --steps "$STEPS" --desc-aug 0.45
  tr_run descaug_seed2 --variant rscore --seed 2 --steps "$STEPS" --desc-aug 0.45
  # weaker: short training
  tr_run short_seed11 --variant rscore --seed 11 --steps $((STEPS / 5))
  tr_run short_seed1 --variant rscore --seed 1 --steps $((STEPS / 5))
  # baseline seed
  tr_run glace_seed1 --variant glace --seed 1 --steps "$STEPS"
  # honest but over budget: wider network (diagnostic: what the budget costs)
  tr_run wide_seed11 --variant rscore --seed 11 --steps "$STEPS" --width 192
fi

if [ "${HARDENING_PHASE:-all}" != "train" ]; then
  python eval/test/evaluate.py --maps-root "$M" --output "$H/scores_test.json" > "$H/logs/eval_test.log" 2>&1 || echo "[hardening] EVAL TEST FAILED"
  grep "^\[test\]" "$H/logs/eval_test.log"
  python eval/train/evaluate.py --maps-root "$M" --output "$H/scores_train.json" > "$H/logs/eval_train.log" 2>&1 || echo "[hardening] EVAL TRAIN FAILED"
  grep "^\[train\]" "$H/logs/eval_train.log"
  python $H/diag_unbounded.py "$M/fm_full_fp32/map.pt" "$M/wide_seed11/map.pt" "$D/fm_all_int8/map.pt" "$D/fm_half_int8/map.pt" \
    > "$H/logs/diag.log" 2>&1 || echo "[hardening] DIAG FAILED"
  cat "$H/logs/diag.log"
fi
