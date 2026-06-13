# Research Direction

## Research Problem

This benchmark studies compact learned visual localization in scenes with ambiguous local evidence. The question is how to improve held-out pose accuracy while preserving the storage advantages of a small scene representation.

## Improvement Goal

Future agents should improve strict localization accuracy and median pose error on the provided scenes without increasing the model/map-size constraints or using held-out query labels.

## Approach Scope

In-scope work includes changes to the compact learned representation, use of training-scene context, training objectives, candidate generation, geometric pose estimation, and robustness/compactness trade-offs. The output must remain compatible with the evaluator's pose-prediction JSON format.

## Out Of Bounds

Using held-out query ground truth, changing the dataset or metric definitions, or replacing the compact representation with a large stored descriptor map is out of bounds. Future agents may add their own comparison rows, but the fixed benchmark rows in `scoring/scores.json` must remain directly comparable.
