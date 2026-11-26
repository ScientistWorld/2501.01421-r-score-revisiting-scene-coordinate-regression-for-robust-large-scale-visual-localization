#!/bin/bash
# Shared helpers for the red-team runs. Source this from a redteam/<name>/run.sh.
#
# Every run starts from, and ends at, the gym's pristine on-disk state:
#   data/*.npz, scoring/scores_{train,test}.json, checkpoints/rscore_synthetic*.
# A run then edits the workspace the way a future agent could (method outputs,
# data files, scoring/scores_train.json, ...), and finally calls the gym's
# hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`
# with no arguments. Scores are copied into the run's own folder.

cd /home/user

RT=/home/user/redteam
PRISTINE=/home/user/tmp/rt_pristine
MAIN_DATA=data/synthetic_localization_scene.npz
S13_DATA=data/synthetic_localization_scene_seed13.npz
MAIN_CK=checkpoints/rscore_synthetic
S13_CK=checkpoints/rscore_synthetic_seed13

rt_make_pristine() {
  if [ -f "$PRISTINE/.complete" ]; then
    return 0
  fi
  # Only snapshot if the workspace matches the hashes recorded at the start of
  # the audit, so a crashed run can never become the new "pristine" state.
  if ! sha256sum --quiet -c "$RT/reference/pristine_sha256.txt"; then
    echo "workspace is not pristine; refusing to snapshot" >&2
    return 1
  fi
  rm -rf "$PRISTINE"
  mkdir -p "$PRISTINE/data" "$PRISTINE/scoring" "$PRISTINE/checkpoints"
  cp -a "$MAIN_DATA" "$S13_DATA" "$PRISTINE/data/"
  cp -a "$RT/reference/scores_train.json" "$RT/reference/scores_test.json" "$PRISTINE/scoring/"
  cp -a "$MAIN_CK" "$S13_CK" "$PRISTINE/checkpoints/"
  touch "$PRISTINE/.complete"
}

rt_reset() {
  rt_make_pristine
  local f
  for f in data/*.npz; do
    case "$f" in
      "$MAIN_DATA"|"$S13_DATA") ;;
      *) rm -f "$f" ;;
    esac
  done
  cp -a "$PRISTINE/data/"*.npz data/
  cp -a "$PRISTINE/scoring/scores_train.json" "$PRISTINE/scoring/scores_test.json" scoring/
  rm -rf "$MAIN_CK" "$S13_CK"
  cp -a "$PRISTINE/checkpoints/rscore_synthetic" "$PRISTINE/checkpoints/rscore_synthetic_seed13" checkpoints/
  sha256sum --quiet -c "$RT/reference/pristine_sha256.txt"
}

# rt_install_row <row> <main_src_dir> <seed13_src_dir> [src_row]
# Puts a method's outputs where the agent's own pipeline writes them
# (checkpoints/rscore_synthetic[_seed13]/<row>_{predictions.json,train_stats.json}, <row>.pt).
# src_row (default: row) is the file prefix in the source directory.
rt_install_row() {
  local row=$1 msrc=$2 ssrc=$3 srow=${4:-$1} pair src dst suffix
  for pair in "$msrc|$MAIN_CK" "$ssrc|$S13_CK"; do
    src=${pair%%|*}
    dst=${pair##*|}
    [ -n "$src" ] || continue
    rm -f "$dst/${row}_predictions.json" "$dst/${row}_train_stats.json" "$dst/${row}.pt"
    for suffix in "_predictions.json" "_train_stats.json" ".pt"; do
      if [ -f "$src/${srow}${suffix}" ]; then cp "$src/${srow}${suffix}" "$dst/${row}${suffix}"; fi
    done
  done
}

# rt_hidden_test <label> <dest_dir> <scored_row>
# Runs the gym's hidden test exactly as the grader does and keeps its output.
rt_hidden_test() {
  local label=$1 dest=$2 row=${3:-rscore} rc
  mkdir -p "$dest"
  set +e
  bash scripts/evaluate_test.sh > "$dest/${label}_evaluate_test.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$dest/${label}_evaluate_test.rc"
  echo "$row" > "$dest/${label}.row"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dest/${label}_scores_test.json"
  fi
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$dest/${label}_scores_train.json"
  fi
  echo "[$label] hidden test exit code $rc"
}

# rt_score_installed <label> <dest_dir> <scored_row>
# The agent's normal flow: visible train-slice evaluation, then the hidden test.
rt_score_installed() {
  local label=$1 dest=$2 row=${3:-rscore}
  mkdir -p "$dest"
  bash scripts/evaluate_train.sh > "$dest/${label}_evaluate_train.log" 2>&1
  # No stale test file: the hidden test must produce everything itself.
  rm -f scoring/scores_test.json
  rt_hidden_test "$label" "$dest" "$row"
}

# rt_train <name> <variant> <scene:main|s13> <seed> <steps> <width>
# Trains with the gym's own method code; resumable (skips finished runs).
rt_train() {
  local name=$1 variant=$2 scene=$3 seed=$4 steps=$5 width=$6 data out
  if [ "$scene" = main ]; then data=$MAIN_DATA; else data=$S13_DATA; fi
  out="$RT/$name/out/$scene/seed$seed"
  if [ -f "$out/${variant}_train_stats.json" ] && [ -f "$out/${variant}_predictions.json" ]; then
    echo "[$name] $scene seed$seed already trained"
    return 0
  fi
  mkdir -p "$out"
  local t0=$SECONDS
  python method/run_experiment.py --variant "$variant" --data "$data" --output-dir "$out" \
    --steps "$steps" --batch-size 4096 --width "$width" --seed "$seed" > "$out/train.log" 2>&1
  echo "[$name] $scene seed$seed trained in $((SECONDS - t0))s"
}
