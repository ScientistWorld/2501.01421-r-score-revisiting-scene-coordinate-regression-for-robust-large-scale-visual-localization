#!/bin/bash
# TEMPORARY (red-team audit job): runs every red-team run under redteam/.
# Restored to the gym's version with git at the end of the audit.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh
