"""Small helpers shared by the red-team shortcut scripts (no gym eval/ imports)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def look_at(camera_center: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - camera_center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward], axis=0)


def camera_centers(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -np.einsum("nji,nj->ni", r, t)


def pnp(pts3: np.ndarray, xy: np.ndarray, k: np.ndarray, reproj: float = 8.0):
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3.astype(np.float32), xy.astype(np.float32), k.astype(np.float32), None,
        reprojectionError=reproj, iterationsCount=5000, confidence=0.999,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return None
    idx = inliers.reshape(-1)
    ok, rvec, tvec = cv2.solvePnP(
        pts3[idx].astype(np.float32), xy[idx].astype(np.float32), k.astype(np.float32), None,
        rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    r_est, _ = cv2.Rodrigues(rvec)
    return r_est.astype(float), tvec.reshape(3).astype(float), int(len(idx))


def write_predictions(path: Path, variant: str, preds: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"variant": variant, "predictions": preds}, indent=1))
    print(f"wrote {path} ({len(preds)} queries)")
