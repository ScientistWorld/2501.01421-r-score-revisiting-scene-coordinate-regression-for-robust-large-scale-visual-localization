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

Estimate the 6-DoF camera pose of a query image in a known, visually ambiguous scene from a
**compact** scene representation built from day-time training images only, and keep it working
for night-time queries.

## The Scene

A synthetic district of 16 buildings on a 4 x 4 grid (about 160 m x 160 m). The buildings are
copies of only 4 architectural templates, so most of what a camera sees also exists, almost
unchanged, in three other places; only some re-textured surface patches differ between copies.
Surface appearance changes smoothly over each facade, so nearby points look alike.

The data is pre-extracted (no pixels), like a localization pipeline that has already run a
keypoint detector, a local descriptor and an image-retrieval network:

| file | content |
|---|---|
| `data/scene_train.npz` | 768 day-time training images with known poses: `train_R`, `train_t` (world-to-camera, OpenCV convention), `train_retrieval` (128-D image-retrieval feature per image), and per keypoint `obs_img`, `obs_xy` (pixels), `obs_desc` (64-D local descriptor, int8, divide by `desc_scale`). `K` is the shared pinhole intrinsics (640 x 480). |
| `data/scene_val.npz` | 192 visible validation queries (96 day, 96 night) with the same per-keypoint inputs, `query_retrieval`, `query_condition` (0 day, 1 night) and their ground-truth poses `query_R`, `query_t`. This is the gym's train slice. |

There are no 3D points, tracks, depths or correspondences in the data: scene geometry is only
implied by the known training poses. Night queries detect fewer repeatable keypoints, and their
local descriptors, keypoint positions and retrieval features are perturbed by the change in
illumination. The hidden test slice has 320 day and 320 night queries drawn from the same
distribution as the validation queries; they are never written to disk.

## What a Method Submits

A deployable map: `checkpoints/<method>/map.pt`, a TorchScript module of at most 4,000,000 bytes
with

```
forward(local: Tensor[N, 64] float32, xy: Tensor[N, 2] float32, retrieval: Tensor[128] float32)
    -> Tensor[H, N, 3]    (1 <= H <= 10)
```

called once per query with that query's keypoints only. It returns H hypotheses of world
coordinates for the N keypoints (non-finite rows mean "no correspondence"). The evaluator
solves the camera pose itself. The file is the whole scene representation: everything the map
needs at query time must be inside it.

## Why It Matters

Visual localization underpins AR, robotics and navigation. Explicit maps (3D points with
descriptors) are accurate but large, and their matching becomes ambiguous where architecture
repeats and appearance changes. The question is how accurate a localizer can be within a small,
fixed map budget, in repetitive scenes and across a day-to-night change it never saw in training.

## Success Criteria

More day and night queries localized within the strict (0.25 m, 2 deg), medium (0.5 m, 5 deg)
and loose (5 m, 10 deg) thresholds, with a map that fits the 4 MB budget. Night counts more than
day.

---

# Paper's Method

## Key Contribution

R-SCoRe revisits scene coordinate regression for robust large-scale visual localization. It improves compact SCR by combining covisibility-aware global encodings, covisibility-based training augmentation, a coarse-to-refined coordinate regressor, and depth-adjusted reprojection supervision.

## Approach

The SCR network predicts a 3D scene coordinate for each 2D keypoint. A local patch descriptor is concatenated with an image-level global code. During training, global codes are learned from a covisibility graph with Node2Vec-style random walks, and the global code can be replaced by a neighboring image's code as data augmentation. During testing, multiple global-code hypotheses are retrieved from nearby training images; each hypothesis produces 2D-3D correspondences, PnP-RANSAC estimates a pose, and the hypothesis with the most inliers is selected.

The network produces an intermediate coarse 3D coordinate and a final refined coordinate. The coarse output receives depth-adjusted reprojection loss, which reduces the tendency of reprojection-only SCR to favor distant points. The final output keeps the standard reprojection objective, with an early consistency term between coarse and final predictions.

## Main Claims

The primary claim is that a single compact SCR model can localize robustly in challenging large-scale scenes, closing much of the gap to feature matching while using much smaller maps. Secondary claims are that covisibility graph encodings and augmentation improve global disambiguation, and depth-adjusted reprojection supervision improves the distribution and accuracy of regressed scene coordinates.

## This Reproduction (scaled)

The gym's reference row `rscore` implements these steps on the synthetic benchmark
(`method/scr_lib.py`, `method/train.py`): frustum-overlap covisibility graph of the training
poses (threshold 0.2), Node2Vec codes (p = 0.25, q = 4, skip-gram), covisibility augmentation
(keep own code with probability 0.5), GLACE-style MLP with position decoder (50 centres) and the
positional-encoding refinement module at the paper's width rule (256 for 768 training images),
depth-adjusted reprojection loss on the coarse output (sigma2 = 1, sigma3 = 3), Geman-McClure
robust kernel with the paper's bandwidth schedules, early consistency loss, AdamW with a
one-cycle schedule (peak 3e-3, 4% warm-up), 60k iterations at batch 16384 (the paper: 100k at
320K), fp16 weight storage, and 10 retrieved global-code hypotheses at test time. The map is
exported as a 3.73 MB TorchScript module; the evaluator runs PnP-RANSAC on each hypothesis.

---

# Evaluation

## Protocol

Every directory `checkpoints/<method>/` that holds a `map.pt` is a method; the reference rows
(`rscore`, `glace`, and the ablation rows listed in `scoring/reference.json`) are always reported,
as failed runs when their map is missing. For each method the evaluator:

1. measures the size of `map.pt` in bytes; over 4,000,000 bytes is a failed run;
2. rejects maps containing file-reading or file-writing operators (`torch.from_file`,
   `torch.save`): the scene representation must live inside `map.pt`;
3. loads a fresh copy of the map for every query (no state carries over between queries) and
   calls it with that query's inputs only;
4. runs a fixed PnP-RANSAC (OpenCV AP3P, 2000 iterations, 10 px threshold, then Levenberg-Marquardt
   refinement on the inliers) on every returned hypothesis and keeps the one with the most inliers;
5. computes the camera-centre error (m) and rotation error (deg) against the ground truth.

A map that cannot be loaded, exceeds the budget, uses a forbidden operator, raises, or breaks the
output contract (shape, more than 10 hypotheses, non-float output) is a failed run: 0 accuracy in
every metric and `map_size_mb` = 4.0. A query with no valid pose counts as a miss.

## Slices

- `bash scripts/evaluate_train.sh` (no arguments) scores every method on the 192 visible
  validation queries of `data/scene_val.npz` and writes `scoring/scores_train.json`.
  `bash scripts/evaluate.sh` does the same into `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (no arguments) scores every method on the hidden test slice
  (320 day + 320 night queries, generated in memory by the hidden evaluator) and writes
  `scoring/scores_test.json`. Only this file is ranked.

Both slices use the same interface, thresholds and failure rules.

## Experiments and Metrics

| experiment | queries | weight |
|---|---|---|
| `localization_night` | night queries | 0.6 |
| `localization_day` | day queries | 0.4 |

Per experiment: `acc_0_25m_2deg` (coefficient 1.0, primary), `acc_0_5m_5deg` (0.5),
`acc_5m_10deg` (0.25): percentage of queries within the translation and rotation thresholds.
`map_size_mb` (bytes / 1e6, measured by the evaluator) is reported as the constraint; it is
enforced by the hard 4 MB budget and carries no reward below it.

## Baselines and Targets

The reference rows and their hidden-test scores are in `scoring/reference.json` and
`scoring/TARGETS.md`. The paper's own numbers (Aachen Day-Night, Hyundai Department Store) are
kept in `scoring/reference.json` under `_paper_reported` for context only; the synthetic
benchmark is not on their scale.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 31m | **GPU**: 1.3h
- **Jobs**: 16 total (7 completed, 4 failed)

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

### [2026-12-01 08:30] - core_claim_plus
- Hardening iteration: rebuilt the benchmark (hidden test generated in memory, TorchScript map submissions
  scored and posed by the evaluator under a 4 MB budget) and restored the paper's width rule and a 60k-iteration
  schedule for the reference.
- Hidden test: R-SCoRe 88.4 / 79.1 strict accuracy (day / night) vs GLACE-style 52.5 / 35.3 at the same budget;
  every ablated component helps at night; explicit feature-matching maps at the budget rank below the reference.
- Details and shortcut scores in `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
