# Evaluation

## Metrics

The main metric is the percentage of query images localized within translation and rotation thresholds. The paper reports threshold triplets such as `(0.25m, 2deg)`, `(0.5m, 5deg)`, and `(5m, 10deg)` for Aachen, and tighter indoor thresholds for Hyundai. Higher localization accuracy is better.

The benchmark also records model/map size as a constraint metric. Lower size is better because the paper's claim is not only accuracy, but accuracy with a compact scene representation.

## Baselines and Targets

The paper compares against feature-matching systems with large maps, pose regression, and prior scene-coordinate-regression methods. The most relevant compact SCR baseline is GLACE. On Aachen Night, GLACE reports 1.0% at `(0.25m, 2deg)` with a 27MB map, while R-SCoRe reports 64.3% with depth supervision and 66.3% without depth supervision using a 47MB map.

This reproduction uses a deterministic synthetic visual-localization benchmark that preserves the evaluation structure: known training poses, ambiguous local observations, held-out query poses, and accuracy thresholds. Scores are not expected to match Aachen or Hyundai numerically, but should demonstrate the same core claim: improved localization accuracy while remaining compact.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the implemented method and the included compact SCR baseline, then call `scripts/evaluate.sh`. Evaluation reads prediction artifacts from `checkpoints/rscore_synthetic` and writes `scoring/scores.json`. Evaluation code must not import from `method/`.
