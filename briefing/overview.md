# Overview

- **Paper ID:** 2501.01421
- **Title:** R-SCoRe: Revisiting Scene Coordinate Regression for Robust Large-Scale Visual Localization
- **Domain:** Computer Vision / Visual Localization
- **TL;DR:** R-SCoRe makes compact scene coordinate regression substantially more robust by using covisibility-aware global encodings and depth-adjusted reprojection training.

## Short Summary

The paper studies visual localization, where a query image must be assigned a 6-DoF camera pose in a known scene. Prior scene coordinate regression methods are compact but brittle under large-scale ambiguity and illumination shift. R-SCoRe improves this family with graph-learned global encodings, covisibility augmentation, a coarse/refinement MLP, and a depth-adjusted reprojection loss. The reported results show large gains over previous SCR methods on Aachen Day-Night and Hyundai Department Store while keeping maps far smaller than feature-matching systems.

## Key Results

- Aachen Night: R-SCoRe reports 64.3% to 66.3% at `(0.25m, 2deg)` with a 47MB map, compared with 1.0% for GLACE at 27MB.
- Hyundai Department Store: R-SCoRe improves over GLACE across all three floors, especially the difficult B1 illumination-shift scene.
- Ablations show that multiple global hypotheses, covisibility augmentation, covisibility encoding, and depth-adjusted supervision each contribute to improved localization.
