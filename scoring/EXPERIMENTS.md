# Experiment Overview

Both experiments score the same submitted map (`checkpoints/<method>/map.pt`, at most 4 MB) on
the hidden test slice of the synthetic aliased-district benchmark; they differ only in the query
condition. The map is built from day-time training images only.

## localization_night (weight 0.6)

Establishes whether a compact scene representation built from day images still localizes
queries taken under a different illumination, where fewer keypoints repeat and local and
image-level appearance are shifted. This mirrors the paper's headline night-time setting, where
compact learned localizers had previously collapsed. Scored by the percentage of night queries
within (0.25 m, 2 deg) [primary], (0.5 m, 5 deg) and (5 m, 10 deg).

## localization_day (weight 0.4)

Establishes the same for day-time queries in the same repetitive district: whether the
representation resolves which of several near-identical buildings the camera is looking at and
recovers a precise pose. Same three thresholds.

## Constraint: map size (both experiments)

`map_size_mb` is the size of the submitted `map.pt` as measured by the evaluator. The paper's
claim is accuracy *at a small map size*; the gym fixes the budget (4 MB) instead of rewarding
size, so gains cannot come from storing a larger scene representation. An over-budget map is a
failed run (zero accuracy in every metric of both experiments).

## Reference rows

The scored rows are the reproduced method (`rscore`), the earlier compact learned localizer it
improves on (`glace`), and ablations of the reproduced method that each remove one of its
components. Their hidden-test numbers are in `scoring/reference.json`.
