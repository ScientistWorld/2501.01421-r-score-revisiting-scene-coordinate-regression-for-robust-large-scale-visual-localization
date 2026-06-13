# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-13 19:03] - none
- Read the R-SCoRe paper and extracted the core algorithmic requirements.
- Implemented a scaled synthetic visual-localization benchmark and the R-SCoRe computation path.
- Packaged scripts, environment setup, evaluation, and reference scoring metadata.
- Submitted a first container job to verify the method and baseline run end-to-end.

### [2026-06-13 19:15] - none
- First job built the container, installed dependencies, and generated the synthetic dataset.
- Job failed during inference on a PyTorch checkpoint loading compatibility issue.
- Patched checkpoint loading and resubmitted the smoke test.

### [2026-06-13 19:25] - core_claim
- Second job ran the GLACE-style baseline and R-SCoRe end-to-end on the synthetic benchmark.
- R-SCoRe improved strict pose accuracy from 35.0% to 55.0% with the same 0.152M-parameter compact regressor.
- Job failed only at final validation because `reference.json` did not list all emitted diagnostic metrics; the scoring schema has been patched.

### [2026-06-13 19:32] - core_claim
- CPU validation job passed with the reproduced scores.
- Added a second deterministic synthetic setting to test the claim beyond one scene.
- Submitted an expanded GPU run for `core_claim_plus`.

## Stop Justification
- Not stopped. Core claim is reached; an expanded two-setting run is being submitted next.
