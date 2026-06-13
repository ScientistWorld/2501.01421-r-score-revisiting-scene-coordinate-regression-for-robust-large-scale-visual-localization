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
