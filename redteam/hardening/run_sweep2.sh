#!/bin/bash
# Design sweep 2 (diagnostic): candidate worlds where appearance is less point-distinctive
# (smooth-field dominated, strongly view-dependent, or both).  Per world: the R-SCoRe
# reference recipe (15k steps), the strengthened brute-force explicit maps (epipolar-guided
# SfM with the known poses; PCA-16 and int8 at the 1.5 MB budget, with and without the query
# ratio test, and the unbounded int8 map), scored on day and two mild night settings.
# Also scores the paper-width (256) R-SCoRe of world W0 from sweep 1.  Resumable.
set -uo pipefail
cd /home/user
H=redteam/hardening
S=$H/sweep
L=$H/logs
mkdir -p "$S" "$L"
START=$(date +%s)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NP=$(nproc)
MAXP=$(( NP > 2 ? NP - 1 : 1 ))
PER=${PER:-4}
CONDS=day,N3,N4
elapsed() { echo $(( ($(date +%s) - START) / 60 )); }
note() { echo "[sweep2 $(date +%H:%M:%S) +$(elapsed)m] $*" | tee -a "$L/timeline.log"; }

run_eval() {  # world tag name=map ...
  local world="$1" tag="$2"; shift 2
  if [ -f "$S/${world}_${tag}.json" ]; then return; fi
  python $H/sweep.py eval --world "$world" --conds "$CONDS" --per-region "$PER" --out "$S/${world}_${tag}.json.part" "$@" > "$L/sweep_${world}_${tag}.log" 2>&1 \
    && mv "$S/${world}_${tag}.json.part" "$S/${world}_${tag}.json"
  note "swept $world $tag: $(cut -c1-420 "$L/sweep_${world}_${tag}.log" | tr '\n' ' ')"
}
bg_eval() {
  if [ "$MAXP" -le 1 ]; then run_eval "$@"; return; fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do wait -n; done
  run_eval "$@" &
}

note "sweep2 start (nproc $NP, parallel evals $MAXP)"
for W in Wa Wc Wb; do
  R=$S/$W
  if [ ! -f "$R/data/scene_train.npz" ]; then
    python $H/sweep.py build --world "$W" --root "$R" > "$L/sweep_build_$W.log" 2>&1 || note "$W BUILD FAILED"
    note "$W built: $(grep -h 'top1' "$L/sweep_build_$W.log" | tr '\n' ' ')"
  fi
  if [ ! -f "$R/fm_pca16/map.pt" ]; then
    python $H/fm_map.py --data "$R/data/scene_train.npz" --out \
      fm_pca16=$R/fm_pca16/map.pt:pca16:budget1500000 \
      fm_pca16_nn=$R/fm_pca16_nn/map.pt:pca16:budget1500000:1.0 \
      fm_budget_int8=$R/fm_budget_int8/map.pt:int8:budget1500000 \
      fm_all_int8=$R/fm_all_int8/map.pt:int8:1.0 \
      > "$L/fm_$W.log" 2>&1 || note "FM $W BUILD FAILED"
    note "fm $W: $(grep -h 'points\|FAILED\|tracks\|PCA' "$L/fm_$W.log" | tr '\n' ' ' | cut -c1-500)"
  fi
  bg_eval "$W" fm fm_pca16=$R/fm_pca16/map.pt fm_pca16_nn=$R/fm_pca16_nn/map.pt fm_budget_int8=$R/fm_budget_int8/map.pt fm_all_int8=$R/fm_all_int8/map.pt
  if [ ! -f "$R/rscore/map.pt" ]; then
    t0=$(date +%s)
    python method/train.py --data "$R/data/scene_train.npz" --out-dir "$R/rscore" --variant rscore --seed 11 --steps 15000 > "$L/train_${W}_rscore.log" 2>&1 || note "TRAIN FAILED $W"
    note "trained $W rscore ($(( $(date +%s) - t0 ))s): $(grep -h 'step  *[0-9]* ' "$L/train_${W}_rscore.log" | tail -n 1 | cut -c1-120)"
  fi
  bg_eval "$W" rscore rscore=$R/rscore/map.pt
done
bg_eval W0 w256 w256=$S/W0_w256/map.pt
wait
python $H/sweep.py summary > "$L/sweep_summary.log" 2>&1
cat "$L/sweep_summary.log"
note "sweep2 end"
