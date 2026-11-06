# R-SCoRe: Revisiting Scene Coordinate Regression for Robust Large-Scale Visual Localization

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2501.01421"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2501.01421-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2501.01421](https://arxiv.org/abs/2501.01421) |
|:---|:---|
| **Domain** | Computer Vision / Visual Localization |
| **TL;DR** | R-SCoRe makes compact scene coordinate regression substantially more robust by using covisibility-aware global encodings and depth-adjusted reprojection training. |

## Summary

The paper studies visual localization, where a query image must be assigned a 6-DoF camera pose in a known scene. Prior scene coordinate regression methods are compact but brittle under large-scale ambiguity and illumination shift. R-SCoRe improves this family with graph-learned global encodings, covisibility augmentation, a coarse/refinement MLP, and a depth-adjusted reprojection loss. The reported results show large gains over previous SCR methods on Aachen Day-Night and Hyundai Department Store while keeping maps far smaller than feature-matching systems.

## Problem

Estimate the 6-DoF camera pose of a query image in a known scene using a compact learned scene representation. The benchmark focuses on large or visually ambiguous scenes where local image evidence alone can produce incorrect 2D-3D correspondences.

## The paper's method

R-SCoRe revisits scene coordinate regression for robust large-scale visual localization. It improves compact SCR by combining covisibility-aware global encodings, covisibility-based training augmentation, a coarse-to-refined coordinate regressor, and depth-adjusted reprojection supervision.

## Key results of the paper

- Aachen Night: R-SCoRe reports 64.3% to 66.3% at `(0.25m, 2deg)` with a 47MB map, compared with 1.0% for GLACE at 27MB.
- Hyundai Department Store: R-SCoRe improves over GLACE across all three floors, especially the difficult B1 illumination-shift scene.
- Ablations show that multiple global hypotheses, covisibility augmentation, covisibility encoding, and depth-adjusted supervision each contribute to improved localization.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +206.9 |
| `gpt-5.5-xhigh` | +164.9 |
| `gpt-5.6-terra-xhigh` | +14.9 |
| `gpt-5.6-luna-xhigh` | +13.3 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2501.01421 --mode innovate --agent claude-code
sw evaluate 2501.01421
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

