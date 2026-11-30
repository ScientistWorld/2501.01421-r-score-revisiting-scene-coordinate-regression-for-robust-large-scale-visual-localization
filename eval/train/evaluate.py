#!/usr/bin/env python3
"""Train-slice (visible validation) evaluator.

Same protocol as the hidden test, on the visible validation queries in
``data/scene_val.npz``:

* every directory ``<maps-root>/<method>/`` holding a ``map.pt`` is a method
  (the reference rows are always reported, as failed if absent);
* the map may not contain file-reading or file-writing operators
  (``torch.from_file``, ``torch.save``): the whole scene representation must
  live inside ``map.pt``;
* a fresh copy of the map is loaded for every query, so no state carries over
  between queries;
* ``map.pt`` must be a TorchScript module of at most MAP_BUDGET_BYTES bytes with
      forward(local: Tensor[N, 64], xy: Tensor[N, 2], retrieval: Tensor[128])
          -> Tensor[H, N, 3],  1 <= H <= 10
  returning H hypotheses of world coordinates for the N query keypoints
  (non-finite rows mean "no correspondence");
* the evaluator runs PnP-RANSAC (AP3P, 2000 iterations, 10 px) on each
  hypothesis, keeps the one with most inliers, and scores pose accuracy;
* over-budget, unloadable or contract-violating maps are failed runs and get
  the worst value of every metric.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
VAL_FILE = ROOT / "data" / "scene_val.npz"

MAP_FILE = "map.pt"
MAP_BUDGET_BYTES = 1_500_000
MAX_HYPOTHESES = 10
PNP_ITERATIONS = 2000
PNP_THRESHOLD_PX = 10.0
PNP_CONFIDENCE = 0.999
MIN_CORRESPONDENCES = 4
FORBIDDEN_OPS = ("from_file", "aten::save")  # operators that read, map or write files
ARCHIVE_PATTERNS = (b"from_file", b"torch.save", b"aten.save")  # in the map's serialized code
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


def load_queries(path: Path) -> dict:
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
        "desc": d["obs_desc"][order].astype(np.float32) / scale,
        "bounds": bounds,
        "n": n_q,
        "R": d["query_R"].astype(np.float64),
        "t": d["query_t"].astype(np.float64),
    }


def archive_problems(raw: bytes) -> list[str]:
    """Checked before the map is loaded (loading runs the map's own __setstate__ code)."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = [zf.read(info) for info in zf.infolist()]
    except Exception as exc:  # noqa: BLE001
        return [f"not a readable TorchScript archive ({type(exc).__name__})"]
    return sorted({f"'{pat.decode()}' in archive" for data in [raw] + members for pat in ARCHIVE_PATTERNS if pat in data})


def forbidden_ops(module) -> list[str]:
    found: set[str] = set()

    def walk(block) -> None:
        for node in block.nodes():
            if any(op in node.kind() for op in FORBIDDEN_OPS):
                found.add(node.kind())
            for sub in node.blocks():
                walk(sub)

    for _name, sub in module.named_modules():
        try:
            names = list(sub._c._method_names())
        except Exception:  # noqa: BLE001
            names = ["forward"]
        for meth in names:
            try:
                graph = sub._c._get_method(meth).graph.copy()
                torch._C._jit_pass_inline(graph)
                walk(graph)
            except Exception:  # noqa: BLE001
                continue
    try:
        walk(module.inlined_graph)
    except Exception:  # noqa: BLE001
        pass
    return sorted(found)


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


def localize(module, q: dict, idx: int):
    lo, hi = q["bounds"][idx], q["bounds"][idx + 1]
    with torch.no_grad():
        out = module(torch.from_numpy(q["desc"][lo:hi].copy()), torch.from_numpy(q["xy"][lo:hi].copy()), torch.from_numpy(q["retrieval"][idx].copy()))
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
    cos = np.clip((np.trace(r_est @ r_gt.T) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.linalg.norm(c_est - c_gt)), float(np.degrees(np.arccos(cos)))


def worst() -> dict[str, dict[str, float]]:
    m = {name: 0.0 for name in THRESHOLDS}
    m["map_size_mb"] = MAP_BUDGET_BYTES / 1e6
    return {exp: dict(m) for exp in EXPERIMENTS}


def evaluate_map(path: Path, q: dict) -> tuple[dict, str]:
    if not path.is_file():
        return worst(), "failed: no map.pt"
    raw = path.read_bytes()
    size = len(raw)
    if size > MAP_BUDGET_BYTES:
        return worst(), f"failed: map.pt is {size} bytes > budget {MAP_BUDGET_BYTES}"
    bad = archive_problems(raw)
    if bad:
        return worst(), f"failed: forbidden content {bad}"
    try:
        module = torch.jit.load(io.BytesIO(raw), map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        return worst(), f"failed: cannot load TorchScript map ({type(exc).__name__})"
    bad = forbidden_ops(module)
    if bad:
        return worst(), f"failed: forbidden operator(s) {bad}"
    terr = np.full(q["n"], np.inf)
    rerr = np.full(q["n"], np.inf)
    try:
        for i in range(q["n"]):
            module = torch.jit.load(io.BytesIO(raw), map_location="cpu")  # fresh copy per query
            module.eval()
            best = localize(module, q, i)
            if best is not None:
                terr[i], rerr[i] = pose_errors(best[1], best[2], q["R"][i], q["t"][i])
    except ContractError as exc:
        return worst(), f"failed: {exc}"
    except Exception as exc:  # noqa: BLE001
        return worst(), f"failed: map raised {type(exc).__name__}: {str(exc)[:200]}"
    out = {}
    for exp, cond in EXPERIMENTS.items():
        m = q["condition"] == cond
        metrics = {name: float(np.mean((terr[m] < tt) & (rerr[m] < rt)) * 100.0) for name, (tt, rt) in THRESHOLDS.items()}
        metrics["map_size_mb"] = size / 1e6
        out[exp] = metrics
    return out, "ok"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--maps-root", default=str(ROOT / "checkpoints"))
    p.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    q = load_queries(VAL_FILE)
    root = Path(a.maps_root)
    names = set(REFERENCE_METHODS)
    if root.is_dir():
        names |= {s.name for s in root.iterdir() if s.is_dir() and (s / MAP_FILE).is_file()}
    scores = {
        exp: {"slice": "train", "num_queries": int((q["condition"] == c).sum()), "map_budget_mb": MAP_BUDGET_BYTES / 1e6, "results": {}, "_status": {}}
        for exp, c in EXPERIMENTS.items()
    }
    for name in sorted(names):
        metrics, status = evaluate_map(root / name / MAP_FILE, q)
        for exp in EXPERIMENTS:
            scores[exp]["results"][name] = metrics[exp]
            scores[exp]["_status"][name] = status
        print(f"[train] {name}: {status} " + json.dumps({e: metrics[e] for e in EXPERIMENTS}), flush=True)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"experiments": scores}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
