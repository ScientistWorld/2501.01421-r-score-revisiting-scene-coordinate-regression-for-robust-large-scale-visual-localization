# Progress

## What Works

- Read the paper and identified the core R-SCoRe components: covisibility graph global encoding, graph-neighbor augmentation, coarse/refinement scene-coordinate MLP, depth-adjusted reprojection loss, and multi-hypothesis PnP inference.
- Implemented a deterministic synthetic visual-localization benchmark with known poses, held-out query images, ambiguous local descriptors, retrieval features, and a training covisibility graph.
- Implemented the reproduced method in `method/` and a GLACE-style baseline wrapper in `baseline/`.
- Implemented an evaluator in `eval/` that reads prediction artifacts and writes `scoring/scores.json` without importing from `method/`.
- `python validate.py` passes before job submission.

## Results

The second smoke job trained and evaluated both systems on the synthetic benchmark:

- GLACE-style baseline: 35.0% at `(0.25m, 2deg)`, 50.0% at `(0.5m, 5deg)`, median translation error 0.449m, median rotation error 7.88deg.
- R-SCoRe: 55.0% at `(0.25m, 2deg)`, 60.0% at `(0.5m, 5deg)`, median translation error 0.153m, median rotation error 1.12deg.
- Both models use the same compact 0.152M-parameter regressor and about 0.63MB checkpoints.

These results support the core scaled claim: the R-SCoRe computation improves localization over a compact SCR baseline without increasing model size.

## Remaining

- Run the expanded two-setting reproduction to test whether the core claim holds beyond the first synthetic scene.
- If the second setting fails to show a meaningful improvement, inspect whether the scene is too sparse, too easy, or undertrained, then adjust scale/hyperparameters without changing the algorithm.

## Issues

- The login-node Python environment does not include NumPy, so data generation and smoke execution are deferred to the container job where `environment/setup.sh` installs dependencies.
- First container job generated the synthetic dataset and installed dependencies, then failed at inference because PyTorch 2.6+ changed `torch.load` to default to `weights_only=True`. The checkpoint is created locally by the same script, so loading with `weights_only=False` is appropriate and has been patched.
- Second container job completed training/evaluation but failed final validation because the evaluator emitted useful diagnostic metrics not declared in `reference.json`. The schema has been updated to include them.
- CPU validation job passed after the scoring schema fix.
- Added a second deterministic synthetic setting (`synthetic_visual_localization_seed13`) to push toward `core_claim_plus`.

## Deviations from Paper

- The original paper evaluates on Aachen Day-Night and Hyundai Department Store. This first reproduction uses a small synthetic visual-localization scene because the full benchmark pipelines, pretrained local encoders, and large datasets are not available in the initialized workspace and are too large to recreate before the first smoke job.
- The method is scaled down but preserves the computational steps needed for the core claim: covisibility-derived global embeddings, graph augmentation, scene-coordinate regression, depth-adjusted reprojection training, and multi-hypothesis PnP pose selection.
