#!/bin/bash
# Job script (hardening iteration): time-budgeted, resumable run of the reference rows, the
# brute-force / adversarial maps, the variants and the official train/test scoring
# (redteam/hardening/run_job.sh), then the workspace validator.
set -uo pipefail
cd /home/user
JOB_BUDGET_MIN="${JOB_BUDGET_MIN:-50}" bash redteam/hardening/run_job.sh
python validate.py --compare 2>&1 | tail -n 40
