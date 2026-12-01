#!/bin/bash
# Reproduce the gym's reference end to end (one GPU): build/verify the benchmark data, train the
# seven reference rows (scripts/reproduce.sh, which also writes scoring/scores.json on the visible
# validation queries), score the train slice and the hidden test slice with the no-argument
# scripts, then validate the workspace.
# The hardening checks of iteration 11 (brute-force / adversarial maps, seeds, variants) are run by
# redteam/hardening/run_job.sh; their results are in redteam/hardening/summary.md and HARDENING.md.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare 2>&1 | tail -n 40
