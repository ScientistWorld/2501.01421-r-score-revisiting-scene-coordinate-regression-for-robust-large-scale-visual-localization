# Evaluation Targets

## Primary: synthetic_visual_localization

Tests whether a compact learned localizer estimates held-out query poses in an ambiguous scene.

- **Metric**: `acc_0_25m_2deg` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Primary: synthetic_visual_localization_seed13

Tests the same localization target on a second deterministic scene with fewer training views.

- **Metric**: `acc_0_25m_2deg` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: synthetic_visual_localization

Tests whether localization gains are achieved with a compact learned scene representation rather than a large stored map in both synthetic experiments.

- **Metrics**: `param_count_M` and `map_size_mb` (lower is better)
- **Run**: `bash scripts/evaluate.sh <output_dir>`

## Robustness Comparators: synthetic_visual_localization

Tests whether the best reported variant outperforms weaker variants on the same synthetic scene. These rows help future agents see whether an apparent improvement is robust or just a single-threshold artifact.

- **Metric**: `acc_0_25m_2deg` (higher is better), with median pose errors as diagnostics
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`
