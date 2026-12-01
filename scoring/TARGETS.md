# Evaluation Targets

All numbers are hidden-test scores (`bash scripts/evaluate_test.sh`, 320 day + 320 night
queries) of the gym's reference rows, reproduced by `bash scripts/reproduce.sh` (seed 11).
Accuracy = % of queries within the threshold. The map budget is 4,000,000 bytes.

## Benefit: localization_night (weight 0.6)

Night queries localized by a map built from day images only.

- **Metrics**: `acc_0_25m_2deg` (primary, coef 1.0), `acc_0_5m_5deg` (0.5), `acc_5m_10deg` (0.25), higher is better
- **Reference (`rscore`)**: 79.1 / 85.9 / 86.6
- **Baseline (`glace`)**: 35.3 / 48.8 / 55.9
- **Run**: `bash scripts/evaluate_test.sh` (hidden), `bash scripts/evaluate_train.sh` (96 visible validation night queries)

## Benefit: localization_day (weight 0.4)

Day queries in the same repetitive district.

- **Metrics**: same three thresholds and coefficients
- **Reference (`rscore`)**: 88.4 / 90.3 / 90.6
- **Baseline (`glace`)**: 52.5 / 60.0 / 63.4
- **Run**: as above (96 visible validation day queries on the train slice)

## Constraint: map size (both experiments)

The paper's claim is accuracy at a small map size. The gym holds the size fixed instead of
trading it off.

- **Metric**: `map_size_mb` (bytes of `map.pt` / 1e6, measured by the evaluator); coefficient 0
- **Constraint**: at most 4.0 MB. An over-budget, unloadable, file-reading/writing or
  contract-violating map is a failed run: 0 in every accuracy metric of both experiments,
  `map_size_mb` = 4.0.
- **Reference**: 3.73 MB (`rscore`), 3.29 MB (`glace`)

## Ablation rows (same metrics, hidden test, night strict / day strict)

| row | removes | night | day |
|---|---|---|---|
| `rscore` | nothing | 79.1 | 88.4 |
| `rscore_no_covis_aug` | covisibility augmentation (Gaussian noise instead) | 72.2 | 88.1 |
| `rscore_no_depth_adjust` | depth-adjusted reprojection loss | 71.2 | 88.4 |
| `rscore_single_hypothesis` | multiple global hypotheses at test time | 55.3 | 66.9 |
| `rscore_r2former_covis_aug` | covisibility-learned global codes (retrieval features instead) | 66.6 | 82.8 |
| `rscore_r2former_multi_hyp` | the above and covisibility augmentation | 28.1 | 55.3 |
| `glace` | all of the paper's changes (GLACE-style baseline) | 35.3 | 52.5 |
