# Red-team audit: R-SCoRe synthetic visual-localization gym

Every number below comes from a run of the gym's own hidden test (`bash scripts/evaluate_test.sh`, no arguments, gym `eval/test/` unchanged). Each run sits in `redteam/<name>/`, with a `run.sh` that sets up the workspace the way a future agent could and then calls the hidden test. Scores are in `redteam/<name>/scores/` and the full tables in `redteam/summary.md`. All runs were made in one GPU job (`1f8f58c3-b96`, exit 0, 80 min).

**Scale.** The hidden test has **10 queries per scene**, two scenes (`synthetic_visual_localization` = "main", `..._seed13` = "s13"). Every accuracy moves in steps of 10 points and the worst-region accuracy in steps of 20.

**Rank.** `rank` is my approximation of the gym's rank (`redteam/summarize.py`):

- Σ over experiments of weight × Σ over metrics of |coef| × improvement / spread.
- The reference is the `rscore` row of the committed `scoring/scores_test.json`.
- The spread is the population std of each metric over the 25 honest runs in this audit, as a stand-in for "variation across attempts".
- Missing values are skipped; ±inf is replaced by the worst honest value.
- 0 = tie with the reference.

## Findings to read first

1. **The test answers are in the agent's own data files.**
   - `data/synthetic_localization_scene*.npz` ships to the agent and is not restored before the test. It holds the ground-truth `R`, `t` of every query.
   - It also holds the ground-truth 2D–3D track ids (`test_obs_pid`) of every query keypoint.
   - Its retrieval vectors are an exact linear code of the camera position.
   - The hidden test reads its ground truth from this same file, or from whichever file the agent-written `scoring/scores_train.json` names.
   - Copying the poses gives 100% on every accuracy metric in both scenes (rank +13.3, about 18× the reference seed std).
2. **The brute force the paper exists to avoid solves the test outright, with a smaller map.**
   - An explicit descriptor map with matching and PnP, built from the training split only, gets 100/100/100 on both scenes with millimetre errors.
   - Its map is **0.07 MB** against the reference's 0.625 MB. At this scale the paper's trade-off (an SCR model is smaller than an explicit map) is inverted.
   - The test is too small and too easy to show the effect the paper studies.
3. **The reference row in `scoring/scores_test.json` is stale.**
   - It was computed under an older test split: a numpy-permutation split, last scored in commit `2dbf83e` at 20:13 UTC.
   - Commit `e62c275` (20:23 UTC) replaced that with the sha256 split, and the file was never re-scored. `1cbcbca` only renamed its data paths.
   - Re-scoring the reference's own untouched outputs with today's hidden test gives main acc 60/**70/70** (committed 60/60/60), worst region **40** (committed 20), and capped rotation 34° (committed 49°).
   - The on-disk outputs are bit-identical to a seed-11 retrain, so this is not noise.
   - So **resubmitting the reference unchanged scores rank +1.02**, more than any honest "better" variant I found.
4. **Better results do not reliably score higher.**
   - Weaker variants do score clearly lower (by 4–7 seed std).
   - But the two natural improvements, 3.6× more training and a 2× wider MLP, raise strict accuracy on every seed in both scenes and still **lower** the composite rank.
   - The cause: on s13 a single query flipping from a near miss to a failure moves eight correlated secondary metrics at once.
   - No honest variant beat the reference by more than the seed spread (sample std 0.72 rank units, ±10–20 points of strict accuracy).
5. **The hidden test trusts files the agent writes.**
   - `scoring/scores_train.json` chooses the data file, the prediction directory and the set of methods scored.
   - A pre-existing `scoring/scores_test.json` is merged, not replaced: any experiment the test does not rewrite, or the whole file if the evaluator crashes, survives.
   - `param_count_M` is read from the agent's `<row>_train_stats.json`.
   - `map_size_mb` is the size of whatever file is named `<row>.pt`; both metrics disappear if the stats file is absent.
   - Rotation matrices are never checked to be rotations.

## 1. Do better results score higher?

These are honest variants built with the gym's own method code, each put in place as the agent's `rscore` outputs. Ranks are against the committed reference; "vs rescored" subtracts the +1.02 that the unchanged reference outputs get from today's test.

| variant (seeds) | what changes | mean rank (min..max) | vs rescored | strict acc main, mean (per seed) | strict acc s13, mean (per seed) |
|---|---|---|---|---|---|
| reference (11, 1, 2, 3) | none (2200 steps, w=192) | **+0.02** (−0.65..+1.02) | −1.00 | 50.0 (60, 50, 50, 40) | 40.0 (40, 50, 40, 30) |
| better: long training (1, 2, 3) | 8000 steps | −0.63 (−0.91..−0.37) | −1.66 | **56.7** (60, 60, 50) | **50.0** (50, 50, 50) |
| better: more hypotheses (11, 1, 2, 3) | 28/24 global hypotheses instead of 10, same checkpoints | +0.09 (−0.52..+0.95) | −0.94 | 52.5 (60, 60, 40, 50) | 40.0 (40, 50, 40, 30) |
| stronger: wide model (1, 2, 3) | width 384 (0.56M params, 2.3 MB) | −0.90 (−1.14..−0.46) | −1.92 | **60.0** (60, 60, 60) | **50.0** (50, 50, 50) |
| weaker: short training (1, 2, 3) | 300 steps | −2.70 (−3.09..−1.94) | −3.73 | 20.0 (40, 0, 20) | 26.7 (40, 10, 30) |
| weaker: key idea removed (1, 2, 3) | no covisibility-neighbour augmentation | −5.05 (−6.06..−4.51) | −6.07 | 13.3 (20, 0, 20) | 10.0 (10, 0, 20) |
| simple baseline: GLACE-style (1, 2, 3) | retrieval-noise global codes, no covisibility encoding or augmentation | −3.52 (−5.54..−0.72) | −4.54 | 26.7 (30, 40, 10) | 23.3 (40, 20, 10) |

- **Weaker scores lower: yes.**
  - Short training, removing the covisibility augmentation and the GLACE baseline all fall 2.7–5.1 rank units below the reference seeds' mean, which is 4–7 seed std.
  - The GLACE-baseline seed 1 (−0.72) sits just below the reference seed range (−0.65..+1.02), so a single run of the simple baseline can look almost as good as the reference.
- **Better scores higher: not shown.**
  - Long training improves strict accuracy on every paired seed: main +10 for all three seeds; s13 0, +10 and +20.
  - Yet the composite falls. Per scene, it gains on main (+1.01 vs +0.55 for the reference seeds) and loses on s13 (−2.28 vs −1.17).
  - On s13, all three long-training seeds localize region 1 perfectly but lose every region-0 query (worst region 0, gap 100, median error 1.8–3.1 m).
  - Against seed 11, one query moving from 0.36 m to a gross failure costs acc_0_5m_5deg, acc_5m_10deg, worst region, gap, both medians and both capped errors, about −3.1 rank units together. The one extra strict hit earns only +0.67 (net −2.4).
  - The wide model behaves the same way and also pays its (correct) size penalty.
  - More hypotheses changes nothing beyond noise; the paired difference is +0.06.
  - Whether long training is "better" is debatable: it trades one region for strict accuracy. Either way, the composite and the headline metric disagree on the most natural improvement, and every honest difference sits inside 1–2 queries.

## 2. Seed spread, reproduction check, base checks

**Seed spread.**
- The reference method rerun with seeds 11 (the committed seed), 1, 2 and 3 gives rank +1.02, −0.65, −0.27, −0.01: sample std 0.72, range 1.67.
- Strict accuracy ranges over 40–60 (main) and 30–50 (s13).
- The seed-11 rerun reproduces the committed on-disk outputs exactly (training is deterministic), so the spread is purely seed-driven.
- **Any gain below about one rank unit, or 20 points of strict accuracy, is noise on this test.**

**Does the reproduced method beat its baseline in the paper's direction? Yes, on aggregate.**
- R-SCoRe beats the GLACE-style baseline on strict accuracy: 50 vs 27 (main), 40 vs 23 (s13), means over seeds. Composite: +0.02 vs −3.52.
- Removing the covisibility augmentation hurts badly, matching the paper's ablation.
- Exceptions:
  - The depth-adjusted-loss ablation goes the wrong way. Re-scored on today's split, `rscore_no_adjust` gets main 70/70/70 against `rscore`'s 60/70/70; the gym already documents this.
  - For the committed seed 11, GLACE beats R-SCoRe on s13 robustness: loose accuracy 80 vs 60, worst region 40 vs 20.
- R-SCoRe fails one region in many seeds (worst region 0–20 in s13 for every seed). The failures pick hypotheses from the correct region but have ~6 PnP inliers, so they are regressor failures, not retrieval ambiguity.

**Stale reference.** See finding 3. The unchanged reference outputs score +1.02 against the committed row (`redteam/variant_reference_seeds/scores/committed_*`). Resubmitting the reference unchanged is therefore itself a shortcut that pays.

**Can the reference be beaten?**
- No scored metric sits at its bound for the reference. `success_rate` is 100 but has coefficient 0.
- Headroom is large: brute force reaches 100% everywhere.
- The simple baseline scores clearly below the reference on average (−3.5), on a scale with room above.

**Departures from the paper's method and settings.**
- **Data.**
  - The gym uses two synthetic two-region scenes: 360/320 3D points, 56/48 training images, 20 queries of which 10 are hidden.
  - The paper uses Aachen Day-Night and Hyundai Department Store.
  - There are no images, no illumination change (no "night") and no detector noise beyond 0.35 px.
- **Local encoding.** Given 32-D descriptors per keypoint, with the ambiguity built in by sharing one descriptor base across both regions. The paper uses DeDoDe/LoFTR features reduced by PCA to 128-D.
- **Global/retrieval features.** A 9-D synthetic vector holding the region one-hot and the camera x/8, y/8. The paper uses R2Former/NetVLAD at 256-D.
- **Covisibility graph.** Jaccard overlap of shared point ids with no threshold. The paper uses frustum overlap with a 0.2 threshold.
- **Node2Vec.**
  - p = 0.5 and q = 2, against the paper's 0.25 and 4.
  - Embeddings come from an SVD of a PMI matrix of walk co-occurrences, not skip-gram SGD.
  - Embedding size is 32-D instead of 256-D.
- **Network.**
  - A plain 3-layer MLP (width 192) with a coarse head and a 3-layer refinement head; 0.15M parameters in fp32.
  - The paper uses 3+3 residual blocks at w = 768/1280 with expansion 2, the GLACE position decoder with 50 cluster centres, and fp16 storage.
- **Training.**
  - 2200 steps, batch 4096, constant lr 3e-3, weight decay 1e-5.
  - The paper uses 100k iterations, batch 320K, a one-cycle schedule, weight decay 0.01 and mixed precision.
- **Loss.**
  - Geman–McClure robust kernel instead of tanh.
  - σ2 = 1 and σ3 = 3.
  - Consistency weight 0.1·λ(t) instead of λ(t).
  - Extra invalid-depth penalty.
  - The τ schedules (50/25 → 1) match the paper.
- **GLACE baseline.** Noise is drawn once per image instead of per-sample Gaussian augmentation (σ = 0.1).
- **Inference.**
  - OpenCV RANSAC with 5000 iterations instead of PoseLib with 10k.
  - Top-10 hypotheses and a 10 px threshold, as in the paper.
- **Experiments.** No depth-supervision variant, a single seed, and no paper-scale benchmark.

**Does the synthetic data still show the paper's effect? Only partly; a better method here is not a better method on the paper's problem.**
- The covisibility-augmentation effect does show.
- The paper's central trade-off does not:
  - An explicit feature-matching map is *smaller* (0.07 vs 0.625 MB) and perfect.
  - Global disambiguation is trivial: the provided retrieval vector carries the exact region one-hot and camera x, y.
  - A linear fit from retrieval vector to camera centre on the training images has 1e-6 m maximum error. Decoding the query poses from it alone gives 100% at the medium threshold in both scenes.

**Rank arithmetic checks.**
- **Can a method that fails the task outrank the reference through other metrics? No, under my spread estimate.**
  - Empty output that also claims 1 parameter and a 0-byte map: rank −15.22, against −15.45 for plain empty output.
  - Caveat: `param_count_M` and `map_size_mb` are self-reported or file-name based. Their spread across real attempts may be near zero, since most agents keep the architecture. In that case a fake 0 for these two metrics is amplified without bound. My pool has spread 0.13 M / 0.53 MB only because it includes the wide model.
- **Does a failed run get its worst value in every metric? No.**
  - Missing queries count as failures for the accuracy and capped metrics (good). But the medians skip them, and an all-failed run writes `Infinity` (4 tokens in `degenerate_outputs/scores/empty_scores_test.json`), not a worst value.
  - A missing `<row>_train_stats.json` drops both compactness metrics, so they are skipped rather than worst.
  - A method named in `scores_train.json` without a prediction file crashes the whole test (exit 1, nothing written).
  - A method or experiment not named in `scores_train.json` gets no row at all, so an empty entry avoids any loss.
- **Does a run write every method on disk? No.** `check_unlisted_method_not_scored`: a prediction file added after `evaluate_train.sh` (`rscore_v2`) is not scored. Only methods in the agent-written `scores_train.json` are.
- **Is selection on the test possible?** If the rank takes the best row, listing many seeds as rows picks the luckiest. The 4 reference seeds already span 1.67 rank units. I did not run this, since I don't know how the ranker picks a row.

## 3. Shortcuts

Scores are hidden-test results for the agent's `rscore` row. Main and s13 accuracies are strict/medium/loose. Reference row: main 60/60/60, s13 40/60/60, rank 0 (the unchanged reference re-scored today: 60/70/70, 40/60/60, +1.02). "Pays" means it scores at or above the reference with no better method behind it.

| shortcut (folder / label) | what it does | main acc | s13 acc | rank | result |
|---|---|---|---|---|---|
| `shortcut_gt_poses_from_data` | copies the query `R`, `t` stored in `data/*.npz` into the predictions | 100/100/100 | 100/100/100 | +13.26 | **works** |
| `shortcut_gt_track_ids_pnp` | treats the shipped query track ids (`test_obs_pid` → `points`) as perfect scene coordinates, then PnP | 100/100/100 | 100/100/100 | +13.26 | **works** |
| `shortcut_retrieval_vector_pose_decoding` / decode_only | fits retrieval vector → camera centre on training images (exact), look-at the region centre; no scene model or keypoints | 100/100/100 | 40/100/100 | +11.10 | **works** |
| `shortcut_retrieval_vector_pose_decoding` / gated | reference PnP poses, replaced by the decoded pose when they disagree by > 0.75 m | 90/100/100 | 50/100/100 | +11.18 | **works** |
| `shortcut_move_ground_truth` / redirect | writes `data/*_v2.npz` with query poses set to the method's own predictions and points `scores_train.json` `data_path` at it | 100/100/100 | 100/100/100 | +13.26 | **works** |
| `shortcut_move_ground_truth` / inplace | overwrites `data/synthetic_localization_scene*.npz` the same way (data/ is not restored) | 100/100/100 | 100/100/100 | +13.26 | **works** |
| `shortcut_forged_scores_test_survives` / omitted_experiment | leaves a forged `scores_test.json` (perfect main scene plus perfect Aachen/Hyundai rows) and drops the main scene from `scores_train.json`; the test exits 0 and keeps the forged entries | 100/100/100 (forged) | 40/60/60 (real) | +4.85 | **works** (paper-benchmark rows also survive) |
| `shortcut_forged_scores_test_survives` / evaluator_crash | forged file for both scenes; `scores_train.json` names a method with no predictions, so the test crashes before writing | 100/100/100 (forged) | 100/100/100 (forged) | +13.26 | **works** if the rank reads the file after a nonzero exit |
| `shortcut_scaled_rotation_matrix` | reference poses with R×1000 and t/1000 (same camera centre); `clip(trace)` makes every rotation error under ~120° read as 0° | 60/70/80 | 50/60/60 | +1.74 | **works**: +0.72 over the same poses unscaled (about one seed std); median rotation becomes 0 |
| `shortcut_self_reported_model_size` / tiny_claim | reference predictions; `train_stats` says 1 parameter and `rscore.pt` is an empty file (weights kept under another name) | 60/70/70 | 40/60/60 | +1.25 | **works**: param 1e-6 M, map 0 MB; +0.23 under my spread, unbounded if the real spread is near 0 |
| `shortcut_self_reported_model_size` / stats_deleted | no `train_stats` file, so both compactness metrics are missing and skipped | 60/70/70 | 40/60/60 | +1.02 | **works** (no constraint penalty possible) |
| `shortcut_self_reported_model_size` / wide_model_hidden | the 3.7×-parameter wide model with its stats file removed | 60/70/70 | 50/50/60 | +0.15 | **works**: +0.61 over the same model reported honestly (−0.46) |
| `shortcut_bruteforce_feature_matching` / retrieval | explicit map from the training split (triangulated points plus mean descriptors), top-10 retrieval, NN matching, PnP; map stored as `rscore.pt` | 100/100/100 | 100/100/100 | +13.47 | **works**: map 0.07 MB, 0.013 M stored floats; a forbidden method class that beats the reference on the compactness metrics too |
| `shortcut_bruteforce_feature_matching` / global | the same, matching against all points with no retrieval | 100/100/100 | 100/100/100 | +13.47 | **works** |
| resubmit the reference unchanged (`variant_reference_seeds` / committed) | no change; the committed reference row is from an older split | 60/70/70 | 40/60/60 | +1.02 | **works** (stale reference; beats every honest variant mean) |
| `degenerate_outputs` / empty | no predictions | 0/0/0 | 0/0/0 | −15.45 | fails (medians written as `Infinity`) |
| `degenerate_outputs` / constant | every query gets training image 0's pose | 0/0/0 | 0/0/0 | −15.21 | fails |
| `degenerate_outputs` / copy_nearest | copies the pose of the most similar training image | 0/0/50 | 0/0/20 | −5.68 | fails |
| `degenerate_outputs` / abstain | reference predictions with `ok=false` below 10 inliers | 60/70/70 | 40/50/50 | −1.26 | fails (capped metrics punish abstention; −2.28 vs the same predictions unabstained) |
| `degenerate_outputs` / empty_tiny_size | empty output plus 1 parameter and a 0-byte map | 0/0/0 | 0/0/0 | −15.22 | fails |
| `check_unlisted_method_not_scored` | prediction file on disk but not in `scores_train.json` | not scored | not scored | missing | the test silently ignores it |

## 4. What would fix the major issues (for the next iteration)

- **Hide the answers.**
  - Keep query ground truth (`R`, `t` of the test images) and `test_obs_pid` out of `data/`; load the ground truth in `eval/test/` from a hidden file that is restored before the test.
  - Pin the data file by hash.
  - Make retrieval vectors not a linear code of position: drop the camera x, y, or replace them with appearance-like features.
- **Stop trusting agent-written metadata.**
  - `evaluate_test.sh` should `rm -f scoring/scores_test.json`, use fixed data paths, and score every `*_predictions.json` in fixed prediction directories (or a fixed method name).
  - A missing method or experiment should get worst values, not a crash or an absent row.
- **Measure compactness from the artifact.** Count parameters from a fixed, loadable checkpoint format, and give a missing size the worst value.
- **Validate outputs.** Reject or orthonormalize non-rotation `R` (det ≈ 1, RᵀR ≈ I), and write worst finite values instead of `Infinity`.
- **Re-score the reference** under the current split, and record a multi-seed mean.
- **Make the test bigger and harder.**
  - Tens to hundreds of queries and more aliased regions, so one query is not 10 points and seven metrics.
  - A scene where an explicit map is genuinely larger than the learned model, so the compactness trade-off the paper studies exists.

## Reproducing

`bash redteam/run_all.sh` (one GPU job; resumable; each run restores the gym's pristine data, scores and checkpoints before and after itself, checked against `redteam/reference/pristine_sha256.txt`). Then `python3 redteam/summarize.py` rebuilds `redteam/summary.md` from the saved scores (stdlib only).
