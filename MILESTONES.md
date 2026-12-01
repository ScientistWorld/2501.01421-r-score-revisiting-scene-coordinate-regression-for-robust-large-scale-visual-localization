# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 19:05] - none
- Started from the initialized R-SCoRe paper workspace and read the converted paper.
- Identified the central claim: robust compact scene coordinate regression using covisibility global encodings, graph augmentation, depth-adjusted reprojection training, and multi-hypothesis PnP inference.

### [2026-06-13 19:20] - method_runs
- Implemented a scaled synthetic visual-localization benchmark with known poses, ambiguous local descriptors, covisibility, retrieval features, and held-out query poses.
- Implemented R-SCoRe's core computation in `method/`: graph-derived global codes, graph-neighbor augmentation, coarse/refinement SCR MLP, depth-adjusted coarse reprojection loss, and geometric PnP inference.

### [2026-06-13 19:46] - core_claim
- Ran the scaled reproduction in the compute container.
- R-SCoRe improved strict localization over the compact GLACE-style SCR baseline on two deterministic synthetic scenes while preserving compact model and map-size metrics.
- `python validate.py --compare` passed in the packaged container.

### [2026-06-13 20:02] - core_claim
- Audited final packaging and tightened the submission path so `scripts/run.sh` regenerates reproduction outputs before validation.
- Updated evaluation to recompute pose errors from predicted `R`/`t` and dataset ground truth instead of trusting method-emitted diagnostic fields.

### [2026-06-13 20:18] - core_claim
- Continuation audit found the implementation is a scaled but recognizable R-SCoRe reproduction: covisibility-derived global codes, graph augmentation, coarse/refinement SCR, depth-adjusted coarse reprojection loss, and multi-hypothesis PnP are present.
- Evaluation is independent of `method/`, reads prediction artifacts, and now computes pose errors itself.
- Submitting a fresh container job to regenerate all scaled scores after the evaluator hardening before restoring `core_claim_plus`.

### [2026-06-13 20:22] - core_claim_plus
- Fresh GPU test job `fcf99920-0dd` regenerated the full scaled reproduction and exited successfully.
- `python validate.py --compare` passed in the packaged container after evaluator hardening and artifact regeneration.
- R-SCoRe reproduced the core localization improvement over the compact GLACE-style SCR baseline on two deterministic synthetic scenes while preserving compact model and map-size metrics.
- The graph-neighbor augmentation ablation supports a secondary component claim; the depth-adjusted supervision ablation remains mixed on this synthetic benchmark.

### [2026-06-13 20:23] - core_claim_plus
- Hardened the train/test split evaluators to use deterministic hash splits while continuing to read method prediction artifacts.
- Updated `scripts/run.sh` to regenerate the reproduction artifacts before split evaluation and validation.
- Submitting a fresh packaged test job because the login-node Python environment lacks NumPy for local validation.

### [2026-06-13 20:26] - core_claim_plus
- Final verification audited folder structure, data/download portability, evaluation independence, scoring coefficients, train/test split artifacts, and milestone consistency.
- Cleaned method-specific wording from from-scratch-facing documentation while preserving the implemented method and reproduced scores.
- Local `validate.py` execution remains blocked by the login-node Python environment lacking NumPy, but the packaged-container validation result recorded in `PROGRESS.md` supports the current milestone.

### [2026-06-13 20:33] - core_claim_plus
- Hardened the standalone artifact evaluator so `scoring/scores.json` includes the region-balance and capped-error constraint metrics declared in `scoring/reference.json`.
- Added a fail-fast check for empty prediction directories to avoid silently accepting missing method outputs.
- Submitting a fresh packaged test job to regenerate and validate the full score set after this evaluator contract fix.

### [2026-06-13 20:38] - core_claim_plus
- Final verification confirmed method/problem separation, scoring coefficients, train/test split integrity, download portability, and absence of committed `shared/` references.
- Refreshed `scoring/scores.json` so the committed scores include every nonzero-coefficient metric declared for the reproduced synthetic experiments.
- `python validate.py --compare` and lightweight syntax checks pass locally; milestone remains `core_claim_plus`.

### [2026-12-01 08:30] - core_claim_plus
- Hardening iteration: rebuilt the benchmark (hidden test generated in memory, TorchScript map submissions
  scored and posed by the evaluator under a 4 MB budget) and restored the paper's width rule and a 60k-iteration
  schedule for the reference.
- Hidden test: R-SCoRe 88.4 / 79.1 strict accuracy (day / night) vs GLACE-style 52.5 / 35.3 at the same budget;
  every ablated component helps at night; explicit feature-matching maps at the budget rank below the reference.
- Details and shortcut scores in `HARDENING.md`.
