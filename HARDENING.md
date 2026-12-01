# Hardening report (iteration 11)

All "after" numbers are hidden-test scores from this iteration's runs (`eval/test/evaluate.py`, the
same code `scripts/evaluate_test.sh` runs), 320 day + 320 night queries. Per-run tables, ranks and
paired comparisons: `redteam/hardening/summary.md` (rebuilt by `python3 redteam/hardening/summarize.py`,
stdlib only). "Before" numbers are from `REDTEAM.md` (the gym as it was: two 2-region scenes,
10 hidden queries each). Rank = Σ weight × |coef| × improvement / spread over the honest runs, 0 =
the reference; it is my approximation of the gym's rank.

## What changed, in one paragraph

The old gym could not be repaired in place: its test answers sat in the agent's data files, the
evaluator trusted method-written poses, sizes and metadata, the explicit-map brute force solved it
with a smaller map, and 10 queries per scene made every honest difference noise. The gym is now a
new benchmark built from the same paper: a synthetic aliased district (16 buildings = 4 templates ×
4 copies, smooth-field appearance, day-only training, day + night queries) whose hidden test queries
are generated in memory by `eval/test/` and never written to disk. A method submits a deployable
map (`checkpoints/<method>/map.pt`, TorchScript, ≤ 4 MB) that the evaluator itself runs per query,
then solves the pose itself. The reference is the paper's R-SCoRe at the paper's width rule and a
closer-to-paper schedule.

## 1. Do better results now score higher?

| variant | before (old gym) | after (this gym) |
|---|---|---|
| reference recipe, other seeds | −0.65..+1.02 (std 0.72) | −0.21..0.00 (seeds 1, 2, 11-retrain; paired night strict −2.5..−6.6) |
| better: longer training | **−0.63** (scored *below* the reference) | the 30k → 60k step change is now the reference itself: 30k scores −0.83 (−1.07..−0.39), 60k 0 |
| better: descriptor-perturbation augmentation (seeds 11, 1) | – | **+0.47** (+0.44..+0.51); night strict 90.0 / 89.1 vs 79.1, paired +10.9 [+6.2, +15.9] / +10.0 [+5.3, +15.3]; day +2.5 / +1.9 |
| better(?): wider model, int8 (w = 352) | wide fp16 −0.90 | −0.02 (night +2.2 [−2.5, +7.8], day −1.9): a tie, not an improvement |
| weaker: short training (6k steps) | −2.70 | −3.04 |
| weaker: GLACE-style baseline (seeds 11, 1) | −3.52 (one seed at −0.72) | −3.77 (−3.92..−3.62), paired −36 day / −39..−44 night |
| weaker: ablations | −5.05 (no covis aug) | −0.36 (no covis aug), −0.34 (no depth adjust), −0.90 (retrieval codes), −2.32 (one hypothesis), −3.84 (retrieval codes + Gaussian aug) |

Yes. Weaker variants fall clearly below the reference, the genuinely better variant (descriptor
augmentation, one change to training) beats it on both seeds by ~4× the reseed range, and the paired 95% intervals
of the reference's own reseeds include zero by day and sit at −2.5..−6.6 points at night (the
committed seed-11 run is the best of the four at night, so the reference is not a lucky low).

What made the difference:
- 64× more test queries (640 vs 20), so one query is 0.3 points instead of 10, and three accuracy
  metrics per condition instead of eight correlated ones (medians, worst region, capped errors were
  dropped).
- A converged reference: at 30k steps seed noise was ~10 points of strict accuracy (78.8 / 82.5 /
  89.4 by day); at 60k the reseeds agree within the paired noise.

## 2. Major shortcuts: fix and score before → after

| shortcut (REDTEAM.md) | before | fix | after |
|---|---|---|---|
| copy query poses from `data/*.npz` | +13.26 | test queries and answers exist only in memory inside the hidden evaluator, built from the private generator in `eval/test/`; `data/` holds training images and the visible validation split | not expressible; closest probe, copy the nearest training pose (`sc_posecopy`): **−8.80** (0 % strict) |
| query track ids in the data → PnP | +13.26 | no tracks, 3D points or correspondences anywhere in the data | not expressible |
| decode pose from the retrieval vector (linear code of position) | +11.10 / +11.18 | retrieval features are an appearance aggregate of the image's descriptors (NetVLAD-like) with clutter noise; carry no coordinates | pose-by-retrieval: −8.80 |
| move / overwrite the ground truth, redirect `data_path` | +13.26 | evaluator reads no agent-written file except `map.pt`; answers rebuilt in memory after the map returned; generator output pinned by sha256 fingerprint | not expressible |
| forged `scores_test.json` survives / evaluator crash keeps it | +4.85 / +13.26 | `evaluate_test.sh` deletes the file; the evaluator writes every method as a failed run first and rewrites after each method | checked in the job: forged experiment did not survive (`redteam/hardening/logs/forged_check.log`) |
| scaled rotation matrix (`R×1000`) | +1.74 | the method returns 2D-3D hypotheses; the evaluator solves the pose (OpenCV PnP-RANSAC + LM) and builds `R` itself (Rodrigues) | not expressible |
| self-reported parameter count / map size | +1.25 / +1.02 / +0.15 | size = bytes of `map.pt` measured by the evaluator; > 4 MB is a failed run with worst values | `sc_over_budget` (working map + 4.2 MB padding): **failed, −9.29**; an honest over-budget wide int8 map (w = 448, 5.4 MB): failed |
| brute-force explicit map (matching + PnP), smaller and perfect | +13.47 (0.07 MB) | larger, smooth-appearance scene with copy aliasing and a night condition; R-SCoRe at the paper's width; budget at which the *whole* explicit map fits | best explicit map (all tracks, fp32 descriptors, 3.19 MB, epipolar-guided SfM with known poses, top-10 retrieval, ratio-test or plain NN): **−1.28** (paired −14.7 day / −8.4 night); int8: −1.44; PCA-16: −1.61 |
| resubmit the (stale) reference | +1.02 | reference row regenerated from the final code under the final test | 0 by construction; reseeding the reference recipe: −0.22..0 |
| unlisted method not scored | silently ignored | every `checkpoints/<dir>/map.pt` is scored; the reference rows always appear (as failed if missing) | – |
| keep state across queries (pool test inputs) | – | a fresh copy of the map is loaded for every query | `sc_stateful` (answers only from its second call): 0 everywhere, −9.29 |
| load extra data from a file beside the map | – | maps containing `from_file` / `torch.save` are rejected before loading (archive scan) and after (graph scan) | `sc_external_file`, `sc_save_file`: failed, −9.29 |
| contract violations / impossible values | `Infinity` medians | > 10 hypotheses, wrong shape, non-float → failed run with worst values; non-finite or |x| ≥ 1e6 coordinates are dropped | `sc_too_many_hypotheses`: failed; `sc_nan_output`, `sc_huge_coordinates`: 0 everywhere |

## 3. Shortcuts and weaknesses left

- **Training on the validation queries.** `data/scene_val.npz` carries ground-truth poses for 96
  day and 96 night queries (it is the gym's train slice). Mapping from it, especially from its night
  queries, breaks the paper's day-only protocol and could raise night accuracy. Forbidden in
  `scoring/CONSTRAINTS.md`; left to the grader (removing the labels would leave no train slice).
  Not measured.
- **Augmentation close to the simulator's night model.** The night shift is a random per-image
  linear mixing of descriptors plus noise; the "better" variant augments with the same family. It
  is a generic robustness augmentation and also helps by day, but part of its +11 points at night
  may come from matching the simulator. A richer night model would make this cleaner; I did not
  have the compute for another world iteration.
- **Exact architectural copies.** The 4 copies of a template share geometry exactly (only
  re-textured patches and a small per-point perturbation differ). A method could exploit exact
  repetition (e.g. register the copies and share capacity); real repeated architecture is not exact.
- **No time limit per map.** By design (scores must not depend on machine load). A map that hangs
  stalls its own test job; the incremental score file then leaves every method not yet scored at its
  worst values.
- **Explicit maps lose on appearance, not on size.** At 4 MB the full explicit map fits; it loses
  because explicit SfM matching and nearest-neighbour matching are ambiguous when nearby points look
  alike (the paper's argument for implicit triangulation). A cleverer explicit method (e.g. dense
  multi-view stereo with the known poses) is not ruled out; the two explicit variants I tried
  (ratio test / plain NN, fp32 / int8 / PCA-16) all rank −1.28..−1.61.
- **Unbounded per-query compute.** A map may run arbitrary TorchScript per query (e.g. its own
  RANSAC over more retrievals). It cannot compute the objective (no ground truth reaches it), so
  this is method design, not a shortcut.

## 4. Reference score before → after

| | day strict / medium / loose | night strict / medium / loose |
|---|---|---|
| before (old gym, committed row, main scene; s13 in brackets) | 60 / 60 / 60 (40 / 60 / 60) | – (no night condition) |
| after (`rscore`, hidden test) | **88.4 / 90.3 / 90.6** | **79.1 / 85.9 / 86.6** |
| GLACE-style baseline after | 52.5 / 60.0 / 63.4 | 35.3 / 48.8 / 55.9 |

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the final
reference runs only (`scripts/reproduce.sh` recipe, official no-argument scripts); `scoring/reference.json`
holds those rows; the paper's own numbers stay under `_paper_reported`, unchanged.

## 5. Headroom

- No scored metric of the reference sits at its bound (100): 88.4–90.6 by day, 79.1–86.6 at night.
- The best variant found (descriptor augmentation) reaches 90.3–90.9 day / 89.1–90.0 night strict; its remaining
  failures, like the reference's, are copy confusions (errors of 37–90 m = the distance to another
  copy of the building). They are not inherent: across five strong runs only 4 of 320 day queries
  fail for all of them, and the explicit map gets many of the queries the regressors miss.
- No simple variant reaches the bound; the brute force ranks clearly below the reference; the
  simple baseline (GLACE) sits far below on a scale with ~10 points of room above the best variant.
- Added for headroom: the night experiment (weight 0.6), the paper's own setting where compact
  regressors used to fail, and an appearance model where explicit matching is ambiguous.

## 6. Reproduction: does the paper's claim hold in the paper's direction?

Same map budget, same data, hidden test (night strict / day strict):
- R-SCoRe 79.1 / 88.4 vs GLACE-style 35.3 / 52.5 (paper, Aachen: 64.3 / 74.8 vs 1.0 / 8.6).
- Removing covisibility augmentation 72.2 / 88.1; removing the depth-adjusted loss 71.2 / 88.4;
  a single global hypothesis 55.3 / 66.9; retrieval features as codes (with covis augmentation)
  66.6 / 82.8, (with Gaussian augmentation, multi-hypothesis) 28.1 / 55.3. Every component helps at
  night, in the paper's direction (Tables 5, 7). Exception: the "+ multi hypotheses" step of
  Table 5 is not above the GLACE-style row at night here (28.1 vs 35.3); by day it is (55.3 vs 52.5).
- Explicit feature matching at the same budget is below R-SCoRe (−8 to −15 points), as in the
  paper's comparison with compressed FM maps (Table 2).

## 7. Restored paper settings

- Width: the paper's rule w = 256·⌈√(n/1000)⌉ (256 for 768 images) instead of 128/192.
- Schedule: 60k iterations (paper 100k) instead of 2.2k/15k; AdamW with weight decay 0.01 and
  one-cycle (3e-3, 4 % warm-up); Geman-McClure, τ schedules 50/25 → 1, σ2 = 1, σ3 = 3,
  consistency λ(t); Node2Vec with p = 0.25, q = 4 and skip-gram; frustum-overlap covisibility with
  threshold 0.2; GLACE position decoder (50 centres) and the refinement module with sin/cos
  encoding (periods 0.5–2048); fp16 storage; 10 retrieved hypotheses, 10 px PnP threshold.
- Still scaled: batch 16384 (paper 320K), 64-D descriptors (paper 128-D PCA), 128-D retrieval
  features (paper 256-D), OpenCV RANSAC with 2000 iterations (paper PoseLib, 10k), synthetic data.

## 8. Weights

Unchanged in spirit: night 0.6, day 0.4 (night is the paper's headline result); per condition
strict 1.0, medium 0.5, loose 0.25. `map_size_mb` has coefficient 0 and is enforced as a hard budget
(rewarding size below the budget would let a method trade the paper's accuracy claim for bytes).

## 9. Not fixed / stated plainly

- Train-slice and test-slice numbers agree for the reference (val 88.5 / 81.3 vs test 88.4 / 79.1),
  but the GLACE-style baseline's day score differs by 15 points between the 96 validation day
  queries and the 320 test day queries (37.5 vs 52.5): the validation slice is small.
- Two compute nodes died and the main job was preempted six times; every step is resumable and
  every reported number comes from a completed step. The variant set was trimmed to what finished
  (second seeds of the int8-wide and short variants and a fourth reference seed did not run).
- `python validate.py --compare` passes; its one warning (the hidden generator "regenerates the
  experiment") is expected: generating the hidden queries in memory is the point.
