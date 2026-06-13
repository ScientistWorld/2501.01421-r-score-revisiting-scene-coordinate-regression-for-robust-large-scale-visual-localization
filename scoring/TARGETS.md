# Evaluation Targets

## Primary: synthetic_visual_localization

Tests whether a compact learned localizer estimates held-out query poses in an ambiguous scene.

- **Metric**: `acc_0_25m_2deg` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: synthetic_visual_localization

Tests whether localization gains are achieved with a compact neural scene representation rather than a large stored map.

- **Metric**: `param_count_M` (lower is better)
- **Run**: `bash scripts/evaluate.sh checkpoints/rscore_synthetic`
