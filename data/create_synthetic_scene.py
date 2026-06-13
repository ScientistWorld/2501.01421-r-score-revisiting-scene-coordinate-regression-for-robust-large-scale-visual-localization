#!/usr/bin/env python3
"""Create a small deterministic visual-localization dataset.

The dataset is synthetic but keeps the benchmark structure used by compact
learned localizers: known training poses, 2D keypoint observations, ambiguous
local descriptors, training-image relationships, retrieval features, and
held-out query poses. Two visually aliased regions contain similar local
descriptors but different world coordinates, so scene-level disambiguation
matters.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def look_at(camera_center: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - camera_center
    forward /= np.linalg.norm(forward)
    up_hint = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    # world-to-camera rotation with OpenCV camera convention: x right, y down, z forward.
    return np.stack([right, down, forward], axis=0)


def project(points: np.ndarray, r: np.ndarray, t: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam = (r @ points.T).T + t[None]
    uvw = (k @ cam.T).T
    xy = uvw[:, :2] / uvw[:, 2:3]
    return xy, cam[:, 2]


def build_scene(seed: int, train_per_region: int, test_per_region: int, points_per_region: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    width, height = 640.0, 480.0
    k = np.array([[525.0, 0.0, width / 2], [0.0, 525.0, height / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    centers = [np.array([-4.0, 0.0, 3.0]), np.array([4.0, 0.0, 3.0])]

    base_desc = rng.normal(size=(points_per_region, 32)).astype(np.float32)
    base_desc /= np.linalg.norm(base_desc, axis=1, keepdims=True)
    points, descs, region_ids = [], [], []
    for rid, center in enumerate(centers):
        pts = center + rng.uniform([-1.5, -1.2, -1.0], [1.5, 1.2, 1.0], size=(points_per_region, 3))
        desc = base_desc + rng.normal(scale=0.035, size=base_desc.shape)
        points.append(pts.astype(np.float32))
        descs.append(desc.astype(np.float32))
        region_ids.append(np.full(points_per_region, rid, dtype=np.int64))
    points = np.concatenate(points)
    descs = np.concatenate(descs)
    region_ids = np.concatenate(region_ids)

    rs, ts, image_region, retrieval = [], [], [], []
    for rid, center in enumerate(centers):
        n_total = train_per_region + test_per_region
        angles = np.linspace(0, 2 * np.pi, n_total, endpoint=False)
        rng.shuffle(angles)
        for angle in angles:
            radius = 5.2 + rng.normal(scale=0.25)
            c = center + np.array([radius * np.cos(angle), radius * np.sin(angle), rng.uniform(-0.25, 0.45)])
            r = look_at(c, center + rng.normal(scale=0.08, size=3))
            t = -r @ c
            rs.append(r.astype(np.float32))
            ts.append(t.astype(np.float32))
            image_region.append(rid)
            retrieval.append(np.r_[np.eye(2)[rid], c[:2] / 8.0, rng.normal(scale=0.03, size=4)])

    rs = np.stack(rs)
    ts = np.stack(ts)
    image_region = np.asarray(image_region, dtype=np.int64)
    retrieval = np.asarray(retrieval, dtype=np.float32)
    retrieval /= np.linalg.norm(retrieval, axis=1, keepdims=True)
    n_train = 2 * train_per_region
    train_idx = np.r_[np.arange(train_per_region), np.arange(train_per_region + test_per_region, train_per_region + test_per_region + train_per_region)]
    test_idx = np.setdiff1d(np.arange(len(rs)), train_idx)

    obs_img, obs_pid, obs_xy, obs_local = [], [], [], []
    for img_id in range(len(rs)):
        xy, depth = project(points, rs[img_id], ts[img_id], k)
        valid = (depth > 1.0) & (depth < 12.0) & (xy[:, 0] > 8) & (xy[:, 0] < width - 8) & (xy[:, 1] > 8) & (xy[:, 1] < height - 8)
        # Keep points from both aliased regions if visible; descriptor ambiguity is intentional.
        ids = np.flatnonzero(valid)
        if len(ids) > 72:
            ids = rng.choice(ids, size=72, replace=False)
        for pid in ids:
            obs_img.append(img_id)
            obs_pid.append(pid)
            obs_xy.append(xy[pid] + rng.normal(scale=0.35, size=2))
            obs_local.append(descs[pid] + rng.normal(scale=0.025, size=descs.shape[1]))

    obs_img = np.asarray(obs_img, dtype=np.int64)
    obs_pid = np.asarray(obs_pid, dtype=np.int64)
    obs_xy = np.asarray(obs_xy, dtype=np.float32)
    obs_local = np.asarray(obs_local, dtype=np.float32)

    train_mask = np.isin(obs_img, train_idx)
    test_mask = np.isin(obs_img, test_idx)
    # Covisibility graph from shared observed 3D points among training images.
    train_pos = {img: i for i, img in enumerate(train_idx)}
    point_sets = []
    for img in train_idx:
        point_sets.append(set(obs_pid[obs_img == img].tolist()))
    covis = np.zeros((n_train, n_train), dtype=np.float32)
    for i, a in enumerate(point_sets):
        for j, b in enumerate(point_sets):
            if i == j:
                continue
            inter = len(a & b)
            union = max(1, len(a | b))
            if inter:
                covis[i, j] = inter / union
    # Remap observation image ids to compact train/test ids for convenience.
    return {
        "K": k,
        "points": points,
        "point_region": region_ids,
        "R": rs,
        "t": ts,
        "image_region": image_region,
        "retrieval": retrieval,
        "train_images": train_idx.astype(np.int64),
        "test_images": test_idx.astype(np.int64),
        "train_obs_img": np.vectorize(train_pos.get)(obs_img[train_mask]).astype(np.int64),
        "train_obs_xy": obs_xy[train_mask],
        "train_obs_local": obs_local[train_mask],
        "train_obs_pid": obs_pid[train_mask],
        "test_obs_img": obs_img[test_mask].astype(np.int64),
        "test_obs_xy": obs_xy[test_mask],
        "test_obs_local": obs_local[test_mask],
        "test_obs_pid": obs_pid[test_mask],
        "covis": covis,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_localization_scene.npz")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-per-region", type=int, default=28)
    parser.add_argument("--test-per-region", type=int, default=10)
    parser.add_argument("--points-per-region", type=int, default=180)
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **build_scene(args.seed, args.train_per_region, args.test_per_region, args.points_per_region))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
