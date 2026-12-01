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
