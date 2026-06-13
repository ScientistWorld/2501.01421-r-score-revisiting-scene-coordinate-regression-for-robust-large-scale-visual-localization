# Research Direction

## Research Problem

This benchmark studies compact scene coordinate regression for visual localization. The question is how to make SCR robust in visually ambiguous scenes while preserving the storage advantages over feature-matching maps.

## Core Contribution

The paper's contribution is in disambiguating and supervising SCR: global context should help choose the correct scene-coordinate mode, and reprojection-only training should better supervise useful near points.

## Approach Scope

Improvements should stay within the SCR family: predict 2D-3D correspondences from observations, then estimate a camera pose with geometric constraints. In-scope changes include different compact global encodings, graph or retrieval strategies, augmentation policies, robust losses, refinement modules, or PnP hypothesis selection.

## Out Of Bounds

Replacing SCR with a conventional large feature-matching/SfM descriptor map is out of bounds. Direct pose regression without scene-coordinate prediction is out of bounds. Training a generic model to output poses without the paper's 2D-3D correspondence computation is out of bounds.
