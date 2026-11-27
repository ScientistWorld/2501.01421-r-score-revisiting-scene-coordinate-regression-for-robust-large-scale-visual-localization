#!/usr/bin/env python3
"""Hidden test-slice evaluator.

Scores every method on disk: each directory ``checkpoints/<method>/`` that holds a
``map.pt`` (plus the reference rows, which are always reported).  For every
method it

1. measures the size of ``map.pt`` in bytes (the whole deployable scene
   representation) and fails the run if it exceeds the fixed budget;
2. loads it as a TorchScript module and calls it on each hidden test query
   with only the query's inputs (local descriptors, keypoints, retrieval
   feature);
3. solves the camera pose itself from the returned 2D-3D correspondence
   hypotheses with a fixed PnP-RANSAC, keeping the hypothesis with the most
   inliers;
4. only then loads the ground truth and computes the pose errors.

A method that cannot be loaded, exceeds the budget, or violates the output
contract is a failed run and receives the worst value of every metric.
Nothing written by the method other than ``map.pt`` is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST_FILE = HERE / "test_queries.npz"

MAP_FILE = "map.pt"
MAP_BUDGET_BYTES = 1_500_000
MAX_HYPOTHESES = 10
PNP_ITERATIONS = 2000
PNP_THRESHOLD_PX = 10.0
PNP_CONFIDENCE = 0.999
MIN_CORRESPONDENCES = 4
REFERENCE_METHODS = (
    "rscore",
    "glace",
    "rscore_no_covis_aug",
    "rscore_no_depth_adjust",
    "rscore_single_hypothesis",
    "rscore_r2former_multi_hyp",
    "rscore_r2former_covis_aug",
)
EXPERIMENTS = {"localization_day": 0, "localization_night": 1}
THRESHOLDS = {
    "acc_0_25m_2deg": (0.25, 2.0),
    "acc_0_5m_5deg": (0.5, 5.0),
    "acc_5m_10deg": (5.0, 10.0),
}


class ContractError(RuntimeError):
    pass


def load_inputs(path: Path) -> dict:
    d = np.load(path)
    obs_q = d["obs_query"].astype(np.int64)
    order = np.argsort(obs_q, kind="stable")
    n_q = len(d["query_condition"])
    bounds = np.searchsorted(obs_q[order], np.arange(n_q + 1))
    scale = float(d["desc_scale"])
    return {
        "K": d["K"].astype(np.float64),
        "condition": d["query_condition"].astype(np.int64),
        "retrieval": d["query_retrieval"].astype(np.float32),
        "xy": d["obs_xy"][order].astype(np.float32),
        "desc": (d["obs_desc"][order].astype(np.float32) / scale),
        "bounds": bounds,
        "n": n_q,
    }


def load_answers(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["query_R"].astype(np.float64), d["query_t"].astype(np.float64)


def solve_pose(pts3d: np.ndarray, xy: np.ndarray, k: np.ndarray):
    ok = np.isfinite(pts3d).all(axis=1) & (np.abs(pts3d) < 1e6).all(axis=1)
    if ok.sum() < MIN_CORRESPONDENCES:
        return None
    obj = np.ascontiguousarray(pts3d[ok], dtype=np.float64)
    img = np.ascontiguousarray(xy[ok], dtype=np.float64)
    try:
        found, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            k,
            None,
            iterationsCount=PNP_ITERATIONS,
            reprojectionError=PNP_THRESHOLD_PX,
            confidence=PNP_CONFIDENCE,
            flags=cv2.SOLVEPNP_AP3P,
        )
    except cv2.error:
        return None
    if not found or inliers is None or len(inliers) < MIN_CORRESPONDENCES:
        return None
    inl = inliers[:, 0]
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], k, None, rvec, tvec)
    except cv2.error:
        pass
    r, _ = cv2.Rodrigues(rvec)
    if not (np.isfinite(r).all() and np.isfinite(tvec).all()):
        return None
    return len(inl), r, tvec.reshape(3)


def run_map(module, q: dict, idx: int):
    lo, hi = q["bounds"][idx], q["bounds"][idx + 1]
    local = torch.from_numpy(q["desc"][lo:hi])
    xy = torch.from_numpy(q["xy"][lo:hi])
    retr = torch.from_numpy(q["retrieval"][idx])
    with torch.no_grad():
        out = module(local, xy, retr)
    if not isinstance(out, torch.Tensor):
        raise ContractError("map output is not a tensor")
    n = hi - lo
    if out.dim() != 3 or out.shape[1] != n or out.shape[2] != 3:
        raise ContractError(f"map output shape {tuple(out.shape)} != (H, {n}, 3)")
    if not (1 <= out.shape[0] <= MAX_HYPOTHESES):
        raise ContractError(f"map returned {out.shape[0]} hypotheses (allowed 1..{MAX_HYPOTHESES})")
    if not out.dtype.is_floating_point:
        raise ContractError("map output is not floating point")
    hyps = out.detach().to(torch.float64).cpu().numpy()
    best = None
    for h in range(hyps.shape[0]):
        res = solve_pose(hyps[h], q["xy"][lo:hi].astype(np.float64), q["K"])
        if res is not None and (best is None or res[0] > best[0]):
            best = res
    return best


def pose_errors(r_est, t_est, r_gt, t_gt) -> tuple[float, float]:
    c_est = -r_est.T @ t_est
    c_gt = -r_gt.T @ t_gt
    terr = float(np.linalg.norm(c_est - c_gt))
    cos = np.clip((np.trace(r_est @ r_gt.T) - 1.0) / 2.0, -1.0, 1.0)
    return terr, float(np.degrees(np.arccos(cos)))


def failed_metrics() -> dict[str, dict[str, float]]:
    worst = {name: 0.0 for name in THRESHOLDS}
    worst["map_size_mb"] = MAP_BUDGET_BYTES / 1e6
    return {exp: dict(worst) for exp in EXPERIMENTS}


def score_map(path: Path, inputs: dict, answers_path: Path, enforce_budget: bool = True) -> tuple[dict, str]:
    """Return ({experiment: metrics}, status)."""
    if not path.is_file():
        return failed_metrics(), "failed: no map.pt"
    size = path.stat().st_size
    if enforce_budget and size > MAP_BUDGET_BYTES:
        return failed_metrics(), f"failed: map.pt is {size} bytes > budget {MAP_BUDGET_BYTES}"
    try:
        module = torch.jit.load(str(path), map_location="cpu")
        module.eval()
    except Exception as exc:  # noqa: BLE001
        return failed_metrics(), f"failed: cannot load TorchScript map ({type(exc).__name__})"
    poses = []
    try:
        for i in range(inputs["n"]):
            poses.append(run_map(module, inputs, i))
    except ContractError as exc:
        return failed_metrics(), f"failed: {exc}"
    except Exception as exc:  # noqa: BLE001
        return failed_metrics(), f"failed: map raised {type(exc).__name__}: {str(exc)[:200]}"
    del module
    # Ground truth is read only after the method has finished.
    r_gt, t_gt = load_answers(answers_path)
    terr = np.full(inputs["n"], np.inf)
    rerr = np.full(inputs["n"], np.inf)
    for i, best in enumerate(poses):
        if best is not None:
            terr[i], rerr[i] = pose_errors(best[1], best[2], r_gt[i], t_gt[i])
    out = {}
    for exp, cond in EXPERIMENTS.items():
        m = inputs["condition"] == cond
        metrics = {}
        for name, (tt, rt) in THRESHOLDS.items():
            metrics[name] = float(np.mean((terr[m] < tt) & (rerr[m] < rt)) * 100.0)
        metrics["map_size_mb"] = size / 1e6
        out[exp] = metrics
    return out, "ok"


def discover_methods(maps_root: Path) -> list[str]:
    names = set(REFERENCE_METHODS)
    if maps_root.is_dir():
        for sub in maps_root.iterdir():
            if sub.is_dir() and (sub / MAP_FILE).is_file():
                names.add(sub.name)
    return sorted(names)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--maps-root", default=str(ROOT / "checkpoints"))
    p.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not TEST_FILE.is_file():
        import build_benchmark  # noqa: PLC0415  (private generator, same directory)

        build_benchmark.build(ROOT)
    inputs = load_inputs(TEST_FILE)
    maps_root = Path(a.maps_root)
    scores = {
        exp: {
            "slice": "test",
            "num_queries": int((inputs["condition"] == cond).sum()),
            "map_budget_mb": MAP_BUDGET_BYTES / 1e6,
            "results": {},
            "_status": {},
        }
        for exp, cond in EXPERIMENTS.items()
    }
    for name in discover_methods(maps_root):
        metrics, status = score_map(maps_root / name / MAP_FILE, inputs, TEST_FILE)
        for exp in EXPERIMENTS:
            scores[exp]["results"][name] = metrics[exp]
            scores[exp]["_status"][name] = status
        print(f"[test] {name}: {status} " + json.dumps({e: metrics[e] for e in EXPERIMENTS}), flush=True)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"experiments": scores}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
