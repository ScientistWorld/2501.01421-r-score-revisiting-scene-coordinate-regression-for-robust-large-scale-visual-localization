# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 19:04] - none
- Read the R-SCoRe paper and identified the required SCR components.
- Initialized the reproduction structure and method-agnostic briefing files.

### [2026-06-13 19:20] - method_runs
- Implemented a scaled R-SCoRe runner with covisibility-derived global encodings, graph-neighbor augmentation, coarse/refinement coordinate regression, depth-adjusted reprojection training, and multi-hypothesis PnP inference.
- Added a deterministic synthetic localization benchmark and a GLACE-style compact SCR baseline.

### [2026-06-13 19:30] - core_claim
- Completed the first synthetic reproduction: R-SCoRe improved strict localization accuracy over the compact SCR baseline while keeping the same parameter count and map size.
- Evaluation writes `scoring/scores.json` from prediction artifacts without importing from `method/`.

### [2026-06-13 19:45] - core_claim_plus
- Reproduced the core claim on a second deterministic synthetic scene seed.
- Added ablation variants for covisibility augmentation and depth-adjusted reprojection supervision for the next job.

### [2026-06-13 20:05] - core_claim_plus
- Audited the continuation workspace and confirmed that the implemented computation follows the R-SCoRe SCR pipeline rather than a surrogate pose regressor.
- Fixed scoring metadata so synthetic reference rows are documented as local benchmark targets rather than paper-reported values, and made reproduction scripts clear stale output artifacts before reruns.

### [2026-06-13 20:15] - core_claim_plus
- Completed the synthetic ablation run. Covisibility-neighbor augmentation was important on the synthetic scene, but depth-adjusted supervision was not beneficial in this scaled setting.
- Fixed validation by adding the ablation method rows to the synthetic benchmark schema.

### [2026-06-13 20:47] - core_claim_plus
- Ran the CPU validation job successfully. `python validate.py --compare` passed inside the container and confirmed the scoring schema, artifact-based evaluation, import separation, and no committed `shared/` paths.
- Final milestone remains `core_claim_plus`: the core R-SCoRe claim is reproduced on two synthetic settings, with one useful ablation, but the scaled setup does not reproduce the paper's depth-adjusted supervision benefit.

## Stop Justification
- Stopped at `core_claim_plus` after a successful container validation job. The environment is packaged and reusable, the core claim is supported on two deterministic synthetic localization settings, and the remaining paper-scale Aachen/Hyundai benchmarks require datasets/model components not available in this workspace.
