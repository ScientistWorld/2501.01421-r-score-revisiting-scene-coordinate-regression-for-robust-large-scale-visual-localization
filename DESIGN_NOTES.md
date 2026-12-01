# Train/Test Evaluation Design Notes (iteration 11, hardened)

## Design

- **Submission**: `checkpoints/<method>/map.pt`, a TorchScript map (<= 4,000,000 bytes) with
  `forward(local[N,64], xy[N,2], retrieval[128]) -> [H<=10, N, 3]` world coordinates per keypoint.
  Every directory with a `map.pt` is scored; the seven reference rows always appear (failed if missing).
- **Evaluator does the science-critical steps itself**: measures the file size, rejects file-reading /
  writing operators (archive scan before loading, graph scan after), loads a fresh copy per query,
  runs a fixed PnP-RANSAC + LM on each hypothesis, keeps the most inliers, computes pose errors.
  Nothing else a method writes is read.
- **Train slice** (`eval/train/evaluate.py`, `scripts/evaluate_train.sh`): 96 day + 96 night visible
  validation queries from `data/scene_val.npz`.
- **Test slice** (`eval/test/evaluate.py`, `scripts/evaluate_test.sh`): 320 day + 320 night queries
  generated in memory from the private generator `eval/test/build_benchmark.py` (seeded; the input
  fingerprint is pinned). Each map runs in its own worker subprocess; the answers are rebuilt only
  after the map has returned for every query; the result line carries a random nonce the map cannot
  know. `scores_test.json` is deleted first, then written with every method as a failed run and
  rewritten after each method.
- **Failure rule**: over budget, unloadable, forbidden operator, exception, or contract violation
  -> 0 accuracy in every metric of both experiments, `map_size_mb` = 4.0.
- `eval/train/` and `eval/test/` share no code; neither imports `method/`.

## Why this shape

See `HARDENING.md`: the previous artifact-based evaluator trusted method-written poses, sizes and
metadata, and its answers lived in the agent's data files.
