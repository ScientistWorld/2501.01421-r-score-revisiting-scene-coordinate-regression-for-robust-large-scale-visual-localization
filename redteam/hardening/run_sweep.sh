#!/bin/bash
# Design-sweep job (diagnostic): brute-force explicit maps and the trained rows under four
# night severities, longer training and the paper's width, and an alternative world with
# smoother appearance.  Training runs in the foreground on the GPU; scoring runs in parallel
# CPU processes in the background.  Resumable: finished sweep files are skipped.
set -uo pipefail
cd /home/user
H=redteam/hardening
S=$H/sweep
M=$H/maps
D=$H/diag_maps
L=$H/logs
mkdir -p "$S" "$M" "$D" "$L"
START=$(date +%s)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MAXP=${MAXP:-6}
PER=${PER:-8}
elapsed() { echo $(( ($(date +%s) - START) / 60 )); }
note() { echo "[sweep $(date +%H:%M:%S) +$(elapsed)m] $*" | tee -a "$L/timeline.log"; }

bg_eval() {  # world tag name=map ...
  local world="$1" tag="$2"; shift 2
  if [ -f "$S/${world}_${tag}.json" ]; then return; fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do wait -n; done
  ( python $H/sweep.py eval --world "$world" --per-region "$PER" --out "$S/${world}_${tag}.json.part" "$@" > "$L/sweep_${world}_${tag}.log" 2>&1 \
      && mv "$S/${world}_${tag}.json.part" "$S/${world}_${tag}.json"; note "swept $world $tag ($(tail -n 1 "$L/sweep_${world}_${tag}.log" | cut -c1-300))" ) &
}

train() {  # out_dir log_name args...
  local out="$1" logname="$2"; shift 2
  if [ -f "$out/map.pt" ]; then return 0; fi
  local t0; t0=$(date +%s)
  rm -rf "$out"
  python method/train.py --out-dir "$out" "$@" > "$L/train_${logname}.log" 2>&1 || note "TRAIN FAILED $logname"
  note "trained $logname ($(( $(date +%s) - t0 ))s): $(grep -h 'step  *[0-9]* ' "$L/train_${logname}.log" | tail -n 1 | cut -c1-120) | $(tail -n 1 "$L/train_${logname}.log" | cut -c1-160)"
}

note "sweep start (nproc $(nproc))"

# W0 brute-force explicit maps (training split only)
if [ ! -f "$M/fm_pca16/map.pt" ]; then
  python $H/fm_map.py --out \
    fm_budget_int8=$M/fm_budget_int8/map.pt:int8:budget1500000 \
    fm_budget_fp16=$M/fm_budget_fp16/map.pt:fp16:budget1500000 \
    fm_pca16=$M/fm_pca16/map.pt:pca16:budget1500000 \
    sc_external_file=$M/sc_external_file/map.pt:external:1.0 \
    fm_full_fp32=$D/fm_full_fp32/map.pt:fp32:1.0 \
    fm_all_int8=$D/fm_all_int8/map.pt:int8:1.0 \
    > "$L/fm.log" 2>&1 || note "FM BUILD FAILED"
  note "fm W0: $(grep -h 'points\|FAILED\|tracks' "$L/fm.log" | tr '\n' ' ' | cut -c1-600)"
fi
bg_eval W0 fm_pca16 fm_pca16=$M/fm_pca16/map.pt
bg_eval W0 fm_budget_int8 fm_budget_int8=$M/fm_budget_int8/map.pt
bg_eval W0 fm_all_int8 fm_all_int8=$D/fm_all_int8/map.pt
bg_eval W0 rscore rscore=checkpoints/rscore/map.pt
bg_eval W0 glace glace=checkpoints/glace/map.pt
bg_eval W0 ref_seed1 ref_seed1=$M/ref_seed1/map.pt

# W1 data (smoother appearance), its rows and its brute-force maps
if [ ! -f "$S/W1/data/scene_train.npz" ]; then
  python $H/sweep.py build --world W1 --root "$S/W1" > "$L/sweep_build_W1.log" 2>&1 || note "W1 BUILD FAILED"
  note "W1 built: $(grep -h 'top1' "$L/sweep_build_W1.log" | tr '\n' ' ')"
fi
train "$S/W1/rscore" W1_rscore --data "$S/W1/data/scene_train.npz" --variant rscore --seed 11 --steps 15000
bg_eval W1 rscore rscore=$S/W1/rscore/map.pt
if [ ! -f "$S/W1/fm_pca16/map.pt" ]; then
  python $H/fm_map.py --data "$S/W1/data/scene_train.npz" --out \
    fm_budget_int8=$S/W1/fm_budget_int8/map.pt:int8:budget1500000 \
    fm_pca16=$S/W1/fm_pca16/map.pt:pca16:budget1500000 \
    fm_all_int8=$S/W1/fm_all_int8/map.pt:int8:1.0 \
    > "$L/fm_W1.log" 2>&1 || note "FM W1 BUILD FAILED"
  note "fm W1: $(grep -h 'points\|FAILED\|tracks' "$L/fm_W1.log" | tr '\n' ' ' | cut -c1-600)"
fi
bg_eval W1 fm_pca16 fm_pca16=$S/W1/fm_pca16/map.pt
bg_eval W1 fm_budget_int8 fm_budget_int8=$S/W1/fm_budget_int8/map.pt
bg_eval W1 fm_all_int8 fm_all_int8=$S/W1/fm_all_int8/map.pt
train "$S/W1/glace" W1_glace --data "$S/W1/data/scene_train.npz" --variant glace --seed 11 --steps 15000
bg_eval W1 glace glace=$S/W1/glace/map.pt

# W0 capacity / training length: 4x steps at the reference width, and the paper's width (256)
train "$S/W0_long60k" W0_long60k --variant rscore --seed 11 --steps 60000
bg_eval W0 long60k long60k=$S/W0_long60k/map.pt
train "$S/W0_w256" W0_w256 --variant rscore --seed 11 --steps 30000 --width 256
bg_eval W0 w256 w256=$S/W0_w256/map.pt
train "$S/W1/long60k" W1_long60k --data "$S/W1/data/scene_train.npz" --variant rscore --seed 11 --steps 60000
bg_eval W1 long60k long60k=$S/W1/long60k/map.pt

# remaining W0 rows (ablations) while the GPU is idle
bg_eval W0 ablations no_covis_aug=checkpoints/rscore_no_covis_aug/map.pt r2former_multi_hyp=checkpoints/rscore_r2former_multi_hyp/map.pt
bg_eval W0 fm_budget_fp16 fm_budget_fp16=$M/fm_budget_fp16/map.pt
wait
python $H/sweep.py summary > "$L/sweep_summary.log" 2>&1
cat "$L/sweep_summary.log"
note "sweep end"
