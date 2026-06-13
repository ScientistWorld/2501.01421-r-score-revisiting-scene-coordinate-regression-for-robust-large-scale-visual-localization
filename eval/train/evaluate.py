#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SPLIT_SEED = 20260113


def stable_split_order(image_id: int, region: int = 0) -> str:
    payload = f"{SPLIT_SEED}:{region}:{image_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pose_error(r_est: np.ndarray, t_est: np.ndarray, r_gt: np.ndarray, t_gt: np.ndarray) -> tuple[float, float]:
    c_est = -r_est.T @ t_est.reshape(3)
    c_gt = -r_gt.T @ t_gt.reshape(3)
    translation_error = float(np.linalg.norm(c_est - c_gt))
    d_r = r_est @ r_gt.T
    cos = np.clip((np.trace(d_r) - 1.0) / 2.0, -1.0, 1.0)
    rotation_error = float(np.degrees(np.arccos(cos)))
    return translation_error, rotation_error


def split_test_images(data: np.lib.npyio.NpzFile) -> list[int]:
    images = np.asarray(data["test_images"], dtype=int)
    if "image_region" in data.files:
        regions = np.asarray(data["image_region"], dtype=int)[images]
        selected = []
        for region in sorted(np.unique(regions)):
            region_images = images[regions == region]
            ordered = sorted((int(i) for i in region_images), key=lambda i: stable_split_order(i, int(region)))
            selected.extend(ordered[: len(ordered) // 2])
        return sorted(selected)
    ordered = sorted((int(i) for i in images), key=stable_split_order)
    return sorted(ordered[: len(ordered) // 2])


def summarize(pred_path: Path, data: np.lib.npyio.NpzFile, image_ids: list[int]) -> dict[str, float]:
    payload = json.loads(pred_path.read_text())
    preds = payload["predictions"]
    ok = []
    terr = []
    rerr = []
    for img in image_ids:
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
        regions = np.asarray(data["image_region"], dtype=int)[np.asarray(image_ids, dtype=int)]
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


def evaluate(data_path: Path, pred_dir: Path) -> tuple[dict[str, dict[str, float]], int]:
    data = np.load(data_path)
    image_ids = split_test_images(data)
    results = {}
    pred_paths = sorted(pred_dir.glob("*_predictions.json"))
    if not pred_paths:
        raise FileNotFoundError(f"no prediction files found under {pred_dir}")
    for path in pred_paths:
        name = path.name.removesuffix("_predictions.json")
        metrics = summarize(path, data, image_ids)
        stats = pred_dir / f"{name}_train_stats.json"
        if stats.exists():
            train_stats = json.loads(stats.read_text())
            metrics["param_count_M"] = train_stats["parameters"] / 1_000_000
            ckpt = pred_dir / f"{name}.pt"
            if ckpt.exists():
                metrics["map_size_mb"] = ckpt.stat().st_size / 1_000_000
        results[name] = metrics
    return results, len(image_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_localization_scene.npz")
    parser.add_argument("--pred-dir", default="checkpoints/rscore_synthetic")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--experiment", default="synthetic_visual_localization")
    args = parser.parse_args()

    data_path = Path(args.data)
    pred_dir = Path(args.pred_dir)
    results, query_count = evaluate(data_path, pred_dir)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        scores = json.loads(out.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {})[args.experiment] = {
        "slice": "train",
        "split": {
            "style": "deterministic_region_stratified_half_split_of_original_test_queries",
            "seed": SPLIT_SEED,
            "num_queries": query_count,
        },
        "data_path": str(data_path),
        "pred_dir": str(pred_dir),
        "results": results,
    }
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
