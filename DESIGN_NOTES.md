# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The test script invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`; the train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Checked that both split evaluators read method artifacts from `*_predictions.json` rather than importing from or re-running `method/`.
- Grepped for train/test cross-imports and hardcoded method-name defaults. The scripts discover method entries from prediction artifacts or from `scores_train.json`.
- Checked for paper-agreement metric names and wall-clock metrics in `scoring/reference.json`; none were added.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.

## Changed

- Replaced the unstratified deterministic half split with a deterministic region-stratified half split for both train and test. This keeps both slices balanced across the synthetic scene's aliased regions, reducing the chance that a shortcut optimized for one region looks robust.
- Added `worst_region_acc_0_5m_5deg` and `region_accuracy_gap_0_5m_5deg` to both synthetic experiments. These metrics make one-region shortcut behavior visible even when aggregate accuracy looks acceptable.
- Added `capped_translation_error_m` and `capped_rotation_error_deg` to both synthetic experiments. These count failures with fixed caps, making selective abstention harder to hide behind median errors.
- Added required `description` fields to metric entries in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The new synthetic train/test metrics are computed by `eval/train/evaluate.py` and `eval/test/evaluate.py`. The legacy `scripts/evaluate.sh` path still uses `eval/evaluate_outputs.py`, which was outside this iteration's edit scope, so a runner should decide whether the legacy full-score evaluator also needs these diagnostics.
- The held-out split remains small because each synthetic dataset has few query images. The region-stratified split improves balance, but metric granularity will still be coarse.
- The evaluators expect future methods to emit one `*_predictions.json` per method with `ok`, `R`, and `t` fields per query. Methods that use a different artifact shape need an adapter before scoring.
