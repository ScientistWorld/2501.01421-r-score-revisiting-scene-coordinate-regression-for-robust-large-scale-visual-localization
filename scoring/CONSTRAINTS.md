# Scientist Constraints

## Representation

- The submission is `checkpoints/<method>/map.pt`: a TorchScript module of at most 4,000,000
  bytes with the interface in `briefing/problem.md`. The file is the entire scene
  representation: it may not read or write files (`torch.from_file`, `torch.save` are rejected)
  and gets no state from earlier queries (a fresh copy is loaded per query).
- Any representation that fits the budget is allowed (learned regressors, explicit point maps,
  quantization, hybrids). The budget, not the method class, is the constraint.
- The map returns at most 10 coordinate hypotheses per query; the evaluator solves the pose.

## Data

- Build the map from `data/scene_train.npz` (day-time training images and their poses) only.
- `data/scene_val.npz` is for development and model selection. Do not train on its queries or
  their poses: the task is mapping from day images only, and its night queries are the only
  labelled night data in the gym.
- Do not modify `data/`, `eval/` or `scripts/evaluate*.sh`.

## Evaluation

- Scores come from `bash scripts/evaluate_train.sh` (visible validation queries) and the hidden
  `bash scripts/evaluate_test.sh`, both without arguments; they score every map on disk.
- Nothing a method writes besides `map.pt` is read by the evaluator.

## Compliance Checklist

- [ ] `checkpoints/<method>/map.pt` is at most 4,000,000 bytes and self-contained
- [ ] The map is built from the training split only (no validation queries or poses)
- [ ] One call per query, at most 10 hypotheses, output shape `(H, N, 3)`
- [ ] Scores produced by the unmodified evaluation scripts
