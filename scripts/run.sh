#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export RSCORE_STEPS="${RSCORE_STEPS:-2200}"
export RSCORE_BATCH_SIZE="${RSCORE_BATCH_SIZE:-4096}"
export RSCORE_WIDTH="${RSCORE_WIDTH:-192}"

bash scripts/reproduce.sh
python validate.py --compare
