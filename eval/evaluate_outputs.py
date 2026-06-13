#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(pred_path: Path, data: np.lib.npyio.NpzFile) -> dict[str, float]:
    payload = json.loads(pred_path.read_text())
    preds = payload["predictions"]
    test_images = [str(int(i)) for i in data["test_images"]]
    ok = [preds.get(i, {}).get("ok", False) for i in test_images]
    terr = np.array([preds.get(i, {}).get("translation_error_m", np.inf) for i in test_images], dtype=float)
    rerr = np.array([preds.get(i, {}).get("rotation_error_deg", np.inf) for i in test_images], dtype=float)
    return {
        "success_rate": float(np.mean(ok) * 100.0),
        "acc_0_25m_2deg": float(np.mean((terr < 0.25) & (rerr < 2.0)) * 100.0),
        "acc_0_5m_5deg": float(np.mean((terr < 0.5) & (rerr < 5.0)) * 100.0),
        "acc_5m_10deg": float(np.mean((terr < 5.0) & (rerr < 10.0)) * 100.0),
        "median_translation_error_m": float(np.median(terr[np.isfinite(terr)])) if np.isfinite(terr).any() else float("inf"),
        "median_rotation_error_deg": float(np.median(rerr[np.isfinite(rerr)])) if np.isfinite(rerr).any() else float("inf"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_rscore_scene.npz")
    parser.add_argument("--pred-dir", default="checkpoints/rscore_synthetic")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment", default="synthetic_visual_localization")
    args = parser.parse_args()
    data = np.load(args.data)
    pred_dir = Path(args.pred_dir)
    results = {}
    for name in ("glace", "rscore"):
        path = pred_dir / f"{name}_predictions.json"
        if path.exists():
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
