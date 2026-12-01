# Research Direction

## Research Problem

Compact visual localization in a repetitive scene across a day-to-night change: a fixed 4 MB
scene representation built from day-time images must localize day and night queries among
near-identical buildings.

## Improvement Goal

Raise strict (0.25 m, 2 deg) localization accuracy at night first, then by day, without
exceeding the map budget, and without losing the medium and loose thresholds. The reference
still fails on roughly a tenth of the queries by confusing one copy of a building with another,
and loses further night queries to imprecise poses, so both global disambiguation and night
robustness leave room.

## Approach Scope

In scope: the scene representation and how it is trained (architecture, objectives,
regularization, augmentation, training length), how query hypotheses are formed and how many
are returned (up to 10), how the budget is spent (precision, quantization, what is stored), and
explicit or hybrid representations that fit the budget.

## Out Of Bounds

Training on the validation queries or their poses, exceeding the budget, loading data from
outside `map.pt`, keeping state across queries, and changing the data, the evaluator or the
metric definitions.
