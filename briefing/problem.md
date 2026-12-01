# Problem Definition

## Research Question

Estimate the 6-DoF camera pose of a query image in a known, visually ambiguous scene from a
**compact** scene representation built from day-time training images only, and keep it working
for night-time queries.

## The Scene

A synthetic district of 16 buildings on a 4 x 4 grid (about 160 m x 160 m). The buildings are
copies of only 4 architectural templates, so most of what a camera sees also exists, almost
unchanged, in three other places; only some re-textured surface patches differ between copies.
Surface appearance changes smoothly over each facade, so nearby points look alike.

The data is pre-extracted (no pixels), like a localization pipeline that has already run a
keypoint detector, a local descriptor and an image-retrieval network:

| file | content |
|---|---|
| `data/scene_train.npz` | 768 day-time training images with known poses: `train_R`, `train_t` (world-to-camera, OpenCV convention), `train_retrieval` (128-D image-retrieval feature per image), and per keypoint `obs_img`, `obs_xy` (pixels), `obs_desc` (64-D local descriptor, int8, divide by `desc_scale`). `K` is the shared pinhole intrinsics (640 x 480). |
| `data/scene_val.npz` | 192 visible validation queries (96 day, 96 night) with the same per-keypoint inputs, `query_retrieval`, `query_condition` (0 day, 1 night) and their ground-truth poses `query_R`, `query_t`. This is the gym's train slice. |

There are no 3D points, tracks, depths or correspondences in the data: scene geometry is only
implied by the known training poses. Night queries detect fewer repeatable keypoints, and their
local descriptors, keypoint positions and retrieval features are perturbed by the change in
illumination. The hidden test slice has 320 day and 320 night queries drawn from the same
distribution as the validation queries; they are never written to disk.

## What a Method Submits

A deployable map: `checkpoints/<method>/map.pt`, a TorchScript module of at most 4,000,000 bytes
with

```
forward(local: Tensor[N, 64] float32, xy: Tensor[N, 2] float32, retrieval: Tensor[128] float32)
    -> Tensor[H, N, 3]    (1 <= H <= 10)
```

called once per query with that query's keypoints only. It returns H hypotheses of world
coordinates for the N keypoints (non-finite rows mean "no correspondence"). The evaluator
solves the camera pose itself. The file is the whole scene representation: everything the map
needs at query time must be inside it.

## Why It Matters

Visual localization underpins AR, robotics and navigation. Explicit maps (3D points with
descriptors) are accurate but large, and their matching becomes ambiguous where architecture
repeats and appearance changes. The question is how accurate a localizer can be within a small,
fixed map budget, in repetitive scenes and across a day-to-night change it never saw in training.

## Success Criteria

More day and night queries localized within the strict (0.25 m, 2 deg), medium (0.5 m, 5 deg)
and loose (5 m, 10 deg) thresholds, with a map that fits the 4 MB budget. Night counts more than
day.
