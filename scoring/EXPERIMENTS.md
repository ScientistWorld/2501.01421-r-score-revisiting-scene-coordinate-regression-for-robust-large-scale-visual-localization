# Experiment Overview

## synthetic_visual_localization

Tests whether the reproduced system can localize held-out query images in a compact visual-localization setting with deliberate perceptual ambiguity. The experiment measures both localization accuracy and representation size so that improvements must preserve the compact-map property central to the paper's claim.

## synthetic_visual_localization_seed13

Tests whether the same conclusion holds on a second deterministic scene instance with fewer training views. This guards against the reproduced improvement being a single-scene artifact while keeping the evaluation task and resource constraints unchanged.
