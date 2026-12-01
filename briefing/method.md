# Paper's Method

## Key Contribution

R-SCoRe revisits scene coordinate regression for robust large-scale visual localization. It improves compact SCR by combining covisibility-aware global encodings, covisibility-based training augmentation, a coarse-to-refined coordinate regressor, and depth-adjusted reprojection supervision.

## Approach

The SCR network predicts a 3D scene coordinate for each 2D keypoint. A local patch descriptor is concatenated with an image-level global code. During training, global codes are learned from a covisibility graph with Node2Vec-style random walks, and the global code can be replaced by a neighboring image's code as data augmentation. During testing, multiple global-code hypotheses are retrieved from nearby training images; each hypothesis produces 2D-3D correspondences, PnP-RANSAC estimates a pose, and the hypothesis with the most inliers is selected.

The network produces an intermediate coarse 3D coordinate and a final refined coordinate. The coarse output receives depth-adjusted reprojection loss, which reduces the tendency of reprojection-only SCR to favor distant points. The final output keeps the standard reprojection objective, with an early consistency term between coarse and final predictions.

## Main Claims

The primary claim is that a single compact SCR model can localize robustly in challenging large-scale scenes, closing much of the gap to feature matching while using much smaller maps. Secondary claims are that covisibility graph encodings and augmentation improve global disambiguation, and depth-adjusted reprojection supervision improves the distribution and accuracy of regressed scene coordinates.

## This Reproduction (scaled)

The gym's reference row `rscore` implements these steps on the synthetic benchmark
(`method/scr_lib.py`, `method/train.py`): frustum-overlap covisibility graph of the training
poses (threshold 0.2), Node2Vec codes (p = 0.25, q = 4, skip-gram), covisibility augmentation
(keep own code with probability 0.5), GLACE-style MLP with position decoder (50 centres) and the
positional-encoding refinement module at the paper's width rule (256 for 768 training images),
depth-adjusted reprojection loss on the coarse output (sigma2 = 1, sigma3 = 3), Geman-McClure
robust kernel with the paper's bandwidth schedules, early consistency loss, AdamW with a
one-cycle schedule (peak 3e-3, 4% warm-up), 60k iterations at batch 16384 (the paper: 100k at
320K), fp16 weight storage, and 10 retrieved global-code hypotheses at test time. The map is
exported as a 3.73 MB TorchScript module; the evaluator runs PnP-RANSAC on each hypothesis.
