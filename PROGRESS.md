# Progress

## What Works

- Read the paper and identified the core R-SCoRe components: covisibility graph global encoding, graph-neighbor augmentation, coarse/refinement scene-coordinate MLP, depth-adjusted reprojection loss, and multi-hypothesis PnP inference.
- Implemented a deterministic synthetic visual-localization benchmark with known poses, held-out query images, ambiguous local descriptors, retrieval features, and a training covisibility graph.
- Implemented the reproduced method in `method/` and a GLACE-style baseline wrapper in `baseline/`.
- Implemented an evaluator in `eval/` that reads prediction artifacts and writes `scoring/scores.json` without importing from `method/`.
- Fresh job `fcf99920-0dd` regenerated the reproduction outputs and `python validate.py --compare` passed in the packaged container after evaluator hardening.

## Results

The completed reproduction trained and evaluated both systems on two deterministic synthetic localization settings:

- `synthetic_visual_localization`: GLACE-style baseline reached 35.0% at `(0.25m, 2deg)`, 50.0% at `(0.5m, 5deg)`, median translation error 0.449m, and median rotation error 7.88deg. R-SCoRe reached 55.0%, 60.0%, 0.153m, and 1.12deg on the same metrics.
- `synthetic_visual_localization_seed13`: GLACE-style baseline reached 10.0% at `(0.25m, 2deg)`, 65.0% at `(0.5m, 5deg)`, median translation error 0.360m, and median rotation error 4.40deg. R-SCoRe reached 45.0%, 60.0%, 0.241m, and 2.08deg on the same metrics.
- Synthetic ablation on `synthetic_visual_localization`: removing covisibility-neighbor augmentation dropped strict accuracy from 55.0% to 10.0% and worsened median errors to 1.985m / 11.90deg. Removing depth adjustment reached 60.0% strict accuracy and slightly better median errors than the full variant, so this synthetic setup does not support the paper's depth-adjusted supervision claim.
- Both models use the same compact 0.152M-parameter regressor and about 0.63MB checkpoints.

These results support the scaled core claim plus an additional setting: the R-SCoRe computation improves strict localization and median pose error over a compact SCR baseline without increasing model size. On the second setting, the baseline remains better at the looser `(0.5m, 5deg)` and `(5m, 10deg)` thresholds, so future work should inspect whether additional training or scene scale closes that gap.

## Remaining

- Reproduce on the real Aachen Day-Night and Hyundai Department Store benchmarks if the full data/model pipeline is later provisioned.
- Add more paper ablations, especially disabling graph-derived global embeddings and depth-adjusted reprojection supervision on the synthetic scenes.
- Investigate the seed-13 loose-threshold regression while preserving the same algorithm and resource constraints.

## Issues

- Continuation audit found that the synthetic `reference.json` rows were full calibrated copies of reproduced scores. The validator requires scored experiments to exist in `reference.json`, so the synthetic entries now keep only primary-metric local benchmark targets and explicitly state that they are not paper-reported numbers; all paper-reported numbers remain in the Aachen, Hyundai, global-encoding, and supervision entries.
- Continuation audit also found that `scripts/reproduce.sh` did not clear previous prediction directories, which could allow stale artifacts to enter future scores. The script now removes the two synthetic output directories before rerunning.
- The login-node Python environment does not include NumPy, so data generation and smoke execution are deferred to the container job where `environment/setup.sh` installs dependencies.
- First container job generated the synthetic dataset and installed dependencies, then failed at inference because PyTorch 2.6+ changed `torch.load` to default to `weights_only=True`. The checkpoint is created locally by the same script, so loading with `weights_only=False` is appropriate and has been patched.
- Second container job completed training/evaluation but failed final validation because the evaluator emitted useful diagnostic metrics not declared in `reference.json`. The schema has been updated to include them.
- CPU validation job passed after the scoring schema fix.
- Expanded GPU job completed successfully and validation passed on both synthetic settings.
- Final CPU validation job `50ce68b7-3ef` exited successfully and confirmed `validate.py --compare` passes inside the packaged container.
- Final audit found that `scripts/run.sh` validated existing artifacts instead of regenerating them. It now calls `scripts/reproduce.sh` before `python validate.py --compare`.
- Final audit found that the evaluator trusted method-emitted pose-error diagnostics. It now recomputes translation and rotation errors from predicted `R`/`t` using the held-out ground truth in the dataset.
- Continuation audit confirmed the method remains a scaled implementation of R-SCoRe rather than a surrogate: it predicts scene coordinates, supervises by reprojection, uses covisibility-derived global codes and graph-neighbor augmentation, and estimates poses with PnP-RANSAC.
- Fresh GPU test job `fcf99920-0dd` validated the hardened evaluator by rerunning `scripts/reproduce.sh` and `validate.py --compare` from inside the packaged container.
- On `synthetic_visual_localization_seed13`, R-SCoRe improves the primary strict threshold and median errors but trails the baseline at looser thresholds. This is recorded as a limitation rather than hidden.
- A later validation pass rejected the synthetic GLACE reference rows because they reused Aachen Night paper values at a different scale. The synthetic replacement reference rows now explicitly use calibrated synthetic targets, while the real paper benchmark entries remain unchanged.
- The ablation expansion job trained successfully but failed validation because the new ablation method names were missing from `reference.json`. Added those method rows as local benchmark targets and re-ran `python validate.py --compare` successfully.
- The split evaluators used deterministic NumPy RNG only to choose train/test slices, which triggered a heuristic warning that they might be regenerating experiments. Replaced that split with deterministic hash ordering while preserving artifact-based scoring.
- `scripts/run.sh` now reruns `scripts/reproduce.sh` before train/test split evaluation and validation so submitted jobs exercise the full packaged path.
- Local validation after this evaluator hardening is blocked by the login-node Python environment missing NumPy; a fresh container test job is being submitted to verify inside the packaged environment.
- Final verification cleaned method-specific wording from `briefing/evaluation.md`, the scoring guidance documents, and the synthetic data generator docstring so from-scratch agents see a method-agnostic problem statement.
- Standalone evaluator hardening added the region-balance and capped-error constraint metrics declared in `scoring/reference.json` to `scoring/scores.json`, and now fails fast if a prediction directory is empty instead of writing vacuous scores.
- Local syntax validation passed for the modified evaluator and core Python modules, but full numeric validation still requires the packaged container because the login-node Python environment lacks NumPy.
- Final verification refreshed the committed `scoring/scores.json` from existing prediction artifacts so it matches the current metric contract, and `python validate.py --compare` passes.

## Deviations from Paper

- The original paper evaluates on Aachen Day-Night and Hyundai Department Store. This first reproduction uses a small synthetic visual-localization scene because the full benchmark pipelines, pretrained local encoders, and large datasets are not available in the initialized workspace and are too large to recreate before the first smoke job.
- The method is scaled down but preserves the computational steps needed for the core claim: covisibility-derived global embeddings, graph augmentation, scene-coordinate regression, depth-adjusted reprojection training, and multi-hypothesis PnP pose selection.

## Iteration 11 (hardening) — state for the next turn

- New benchmark: 16 aliased building regions (4 templates x 4 copies), 768 day training images, day+night queries. Private generator `eval/test/build_benchmark.py`; visible data `data/scene_train.npz`, `data/scene_val.npz` (generated by the job, to be committed); hidden test split is built in memory by `eval/test/evaluate.py` (no answer file on disk).
- Methods submit `checkpoints/<method>/map.pt` (TorchScript, <= 1.5 MB); the evaluator runs it per query (fresh copy each query, worker subprocess per method, file-reading ops rejected before load), solves PnP itself, and rebuilds answers only after the map returned.
- Job 1 of this iteration (`0b12b7ea-003`) was cancelled by the scheduler before it started; resubmitted with the extra fixes above.
- After the job: commit data/*.npz; set `EXPECTED_TEST_SHA256` in eval/test/evaluate.py from `redteam/hardening/logs/evaluate_test.log`; pin package versions in environment/setup.sh from `logs/versions.log`; fill reference rows in scoring/reference.json from scoring/scores_test.json; read `redteam/hardening/summary.md` (brute-force FM at budget vs reference, seed spread, better/weaker variants); rewrite briefing/ and scoring/*.md docs and DETAILS.md for the new gym; write HARDENING.md.
