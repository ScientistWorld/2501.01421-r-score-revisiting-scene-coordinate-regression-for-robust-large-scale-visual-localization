# Overview

- **Paper ID:** 2501.01421
- **Title:** R-SCoRe: Revisiting Scene Coordinate Regression for Robust Large-Scale Visual Localization
- **Domain:** Computer Vision / Visual Localization
- **TL;DR:** R-SCoRe makes compact scene coordinate regression substantially more robust by using covisibility-aware global encodings and depth-adjusted reprojection training.

## Short Summary

The paper studies visual localization, where a query image must be assigned a 6-DoF camera pose in a known scene. Prior scene coordinate regression methods are compact but brittle under large-scale ambiguity and illumination shift. R-SCoRe improves this family with graph-learned global encodings, covisibility augmentation, a coarse/refinement MLP, and a depth-adjusted reprojection loss. The reported results show large gains over previous SCR methods on Aachen Day-Night and Hyundai Department Store while keeping maps far smaller than feature-matching systems.

## Key Results

- Aachen Night: R-SCoRe reports 64.3% to 66.3% at `(0.25m, 2deg)` with a 47MB map, compared with 1.0% for GLACE at 27MB.
- Hyundai Department Store: R-SCoRe improves over GLACE across all three floors, especially the difficult B1 illumination-shift scene.
- Ablations show that multiple global hypotheses, covisibility augmentation, covisibility encoding, and depth-adjusted supervision each contribute to improved localization.

---

# Problem Definition

## Research Question

Estimate the 6-DoF camera pose of a query image in a known scene using a compact learned scene representation. The benchmark focuses on large or visually ambiguous scenes where local image evidence alone can produce incorrect 2D-3D correspondences.

## Why It Matters

Visual localization supports AR, robotics, and navigation. Classical feature-matching systems can be accurate, but their explicit 3D maps and descriptors can become very large. A successful learned localizer should remain accurate while using a much smaller scene representation.

## Success Criteria

A system should output camera poses for held-out query images with low translation and rotation error. It should also keep the learned map compact enough that gains cannot come merely from storing a large descriptor map.

---

# Paper's Method

## Key Contribution

R-SCoRe revisits scene coordinate regression for robust large-scale visual localization. It improves compact SCR by combining covisibility-aware global encodings, covisibility-based training augmentation, a coarse-to-refined coordinate regressor, and depth-adjusted reprojection supervision.

## Approach

The SCR network predicts a 3D scene coordinate for each 2D keypoint. A local patch descriptor is concatenated with an image-level global code. During training, global codes are learned from a covisibility graph with Node2Vec-style random walks, and the global code can be replaced by a neighboring image's code as data augmentation. During testing, multiple global-code hypotheses are retrieved from nearby training images; each hypothesis produces 2D-3D correspondences, PnP-RANSAC estimates a pose, and the hypothesis with the most inliers is selected.

The network produces an intermediate coarse 3D coordinate and a final refined coordinate. The coarse output receives depth-adjusted reprojection loss, which reduces the tendency of reprojection-only SCR to favor distant points. The final output keeps the standard reprojection objective, with an early consistency term between coarse and final predictions.

## Main Claims

The primary claim is that a single compact SCR model can localize robustly in challenging large-scale scenes, closing much of the gap to feature matching while using much smaller maps. Secondary claims are that covisibility graph encodings and augmentation improve global disambiguation, and depth-adjusted reprojection supervision improves the distribution and accuracy of regressed scene coordinates.

---

# Evaluation

## Metrics

The main metric is the percentage of held-out query images localized within translation and rotation thresholds. The evaluator reports strict, medium, and loose pose-accuracy thresholds. Higher localization accuracy is better.

The benchmark also records compactness constraints: learned parameter count and serialized representation size. Lower values are better for these constraints because the task is to improve localization while preserving a compact deployable scene representation.

Diagnostic median and capped mean pose errors are reported to make failure modes visible. They are useful for analysis, but thresholded localization accuracy is the primary success measure.

## Baselines and Targets

The original paper reports results on real outdoor and indoor localization benchmarks. Those published numbers are retained in `scoring/reference.json` for context.

The packaged gym scores deterministic synthetic visual-localization benchmarks that preserve the evaluation structure: known training poses, ambiguous local observations, held-out query poses, and metric pose thresholds. Synthetic scores are not expected to numerically match the real benchmarks, but they should demonstrate useful localization gains while staying within the compactness constraints.

## Evaluation Protocol

Any method should write one prediction artifact per evaluated variant. Each artifact maps query image identifiers to either an invalid-pose marker or an estimated camera rotation and translation.

Run `scripts/evaluate.sh <output_dir>` to score an output directory. The script reads prediction artifacts and dataset files, recomputes pose errors from the predictions and held-out ground truth, and writes `scoring/scores.json`. Evaluation code must not import from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.1h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-13 19:45] - core_claim_plus
- Expanded GPU job passed on two deterministic synthetic localization settings and `python validate.py --compare` succeeded.
- Default setting: R-SCoRe improved strict pose accuracy from 35.0% to 55.0% with the same 0.152M-parameter compact regressor.
- Seed-13 setting: R-SCoRe improved strict pose accuracy from 10.0% to 45.0% and reduced median translation/rotation error, again without increasing regressor size.
- The second setting has worse wide-threshold accuracy for R-SCoRe than the baseline, so the reproduced claim is strongest for strict localization and median error rather than every reported threshold.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.1h
- **Jobs**: 6 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.1h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (4 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 1.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
