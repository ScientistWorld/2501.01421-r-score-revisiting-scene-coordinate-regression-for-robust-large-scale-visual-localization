#!/bin/bash
# Job script (hardening iteration, design sweep): brute-force explicit maps, night severities,
# training length / width, and an alternative world, scored with the hidden-test protocol on
# a separate query stream (redteam/hardening/run_sweep2.sh).
set -uo pipefail
cd /home/user
bash redteam/hardening/run_sweep2.sh
