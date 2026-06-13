# Problem Definition

## Research Question

Estimate the 6-DoF camera pose of a query image in a known scene using a compact learned scene representation. The benchmark focuses on large or visually ambiguous scenes where local image evidence alone can produce incorrect 2D-3D correspondences.

## Why It Matters

Visual localization supports AR, robotics, and navigation. Classical feature-matching systems can be accurate, but their explicit 3D maps and descriptors can become very large. A successful learned localizer should remain accurate while using a much smaller scene representation.

## Success Criteria

A system should output camera poses for held-out query images with low translation and rotation error. It should also keep the learned map compact enough that gains cannot come merely from storing a large descriptor map.
