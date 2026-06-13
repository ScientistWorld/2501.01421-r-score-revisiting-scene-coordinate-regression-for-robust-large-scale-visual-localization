#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pose_error(r_est: np.ndarray, t_est: np.ndarray, r_gt: np.ndarray, t_gt: np.ndarray) -> tuple[float, float]:
    c_est = -r_est.T @ t_est.reshape(3)
    c_gt = -r_gt.T @ t_gt.reshape(3)
    translation_error = float(np.linalg.norm(c_est - c_gt))
    d_r = r_est @ r_gt.T
    cos = np.clip((np.trace(d_r) - 1.0) / 2.0, -1.0, 1.0)
    rotation_error = float(np.degrees(np.arccos(cos)))
    return translation_error, rotation_error


def summarize(pred_path: Path, data: np.lib.npyio.NpzFile) -> dict[str, float]:
    payload = json.loads(pred_path.read_text())
    preds = payload["predictions"]
    test_images = [int(i) for i in data["test_images"]]
    ok = []
    terr = []
    rerr = []
    for img in test_images:
        pred = preds.get(str(img), {})
        has_pose = pred.get("ok", False) and "R" in pred and "t" in pred
        ok.append(bool(has_pose))
        if has_pose:
            this_terr, this_rerr = pose_error(
                np.asarray(pred["R"], dtype=float),
                np.asarray(pred["t"], dtype=float),
                data["R"][img],
                data["t"][img],
            )
            terr.append(this_terr)
            rerr.append(this_rerr)
        else:
            terr.append(np.inf)
            rerr.append(np.inf)
    terr = np.asarray(terr, dtype=float)
    rerr = np.asarray(rerr, dtype=float)
    loose_ok = (terr < 0.5) & (rerr < 5.0)
    region_acc = []
    if "image_region" in data.files:
        regions = np.asarray(data["image_region"], dtype=int)[np.asarray(test_images, dtype=int)]
        for region in sorted(np.unique(regions)):
            mask = regions == region
            if mask.any():
                region_acc.append(float(np.mean(loose_ok[mask]) * 100.0))
    capped_terr = np.minimum(np.where(np.isfinite(terr), terr, 10.0), 10.0)
    capped_rerr = np.minimum(np.where(np.isfinite(rerr), rerr, 180.0), 180.0)
    return {
        "success_rate": float(np.mean(ok) * 100.0),
        "acc_0_25m_2deg": float(np.mean((terr < 0.25) & (rerr < 2.0)) * 100.0),
        "acc_0_5m_5deg": float(np.mean(loose_ok) * 100.0),
        "acc_5m_10deg": float(np.mean((terr < 5.0) & (rerr < 10.0)) * 100.0),
        "worst_region_acc_0_5m_5deg": float(min(region_acc)) if region_acc else float(np.mean(loose_ok) * 100.0),
        "region_accuracy_gap_0_5m_5deg": float(max(region_acc) - min(region_acc)) if len(region_acc) > 1 else 0.0,
        "median_translation_error_m": float(np.median(terr[np.isfinite(terr)])) if np.isfinite(terr).any() else float("inf"),
        "median_rotation_error_deg": float(np.median(rerr[np.isfinite(rerr)])) if np.isfinite(rerr).any() else float("inf"),
        "capped_translation_error_m": float(np.mean(capped_terr)),
        "capped_rotation_error_deg": float(np.mean(capped_rerr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_localization_scene.npz")
    parser.add_argument("--pred-dir", default="checkpoints/rscore_synthetic")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment", default="synthetic_visual_localization")
    args = parser.parse_args()
    data = np.load(args.data)
    pred_dir = Path(args.pred_dir)
    pred_paths = sorted(pred_dir.glob("*_predictions.json"))
    if not pred_paths:
        raise FileNotFoundError(f"no prediction files found under {pred_dir}")
    results = {}
    for path in pred_paths:
        name = path.name.removesuffix("_predictions.json")
        metrics = summarize(path, data)
        stats = pred_dir / f"{name}_train_stats.json"
        if stats.exists():
            train_stats = json.loads(stats.read_text())
            metrics["param_count_M"] = train_stats["parameters"] / 1_000_000
            ckpt = pred_dir / f"{name}.pt"
            if ckpt.exists():
                metrics["map_size_mb"] = ckpt.stat().st_size / 1_000_000
        results[name] = metrics
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        scores = json.loads(out.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {})[args.experiment] = {"results": results}
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
