#!/bin/bash
# Job script (hardening iteration): time-budgeted, resumable run of the reference rows, the
# official train/test scoring, the brute-force / adversarial maps and the seed / variant checks
# (redteam/hardening/run_job.sh), then the workspace validator.
set -uo pipefail
cd /home/user
JOB_BUDGET_MIN="${JOB_BUDGET_MIN:-340}" bash redteam/hardening/run_job.sh
python validate.py --compare 2>&1 | tail -n 40
