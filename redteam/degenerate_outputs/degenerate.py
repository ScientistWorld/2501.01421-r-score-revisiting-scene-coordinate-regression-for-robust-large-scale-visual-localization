#!/usr/bin/env python3
"""Degenerate outputs the score should punish.

empty        : no predictions at all (every query is a failure).
constant     : every query gets the pose of training image 0.
copy_nearest : every query copies the pose of its most similar training image
               (retrieval cosine similarity) - copied input, no geometry.
abstain      : the reference method's own predictions, with ok=false wherever PnP
               found fewer than 10 inliers (selective abstention).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "redteam")
from rt_common import write_predictions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["empty", "constant", "copy_nearest", "abstain"])
    p.add_argument("--data", required=True)
    p.add_argument("--pred", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = np.load(a.data)
    tr = d["train_images"]
    preds = {}
    if a.mode == "constant":
        for img in d["test_images"]:
            preds[str(int(img))] = {"ok": True, "R": d["R"][tr[0]].tolist(), "t": d["t"][tr[0]].tolist()}
    elif a.mode == "copy_nearest":
        f = d["retrieval"] / np.linalg.norm(d["retrieval"], axis=1, keepdims=True)
        for img in d["test_images"]:
            j = tr[int(np.argmax(f[tr] @ f[img]))]
            preds[str(int(img))] = {"ok": True, "R": d["R"][j].tolist(), "t": d["t"][j].tolist()}
    elif a.mode == "abstain":
        ref = json.loads(Path(a.pred).read_text())["predictions"]
        for k, q in ref.items():
            preds[k] = q if q.get("inliers", 0) >= 10 else {"ok": False}
    write_predictions(Path(a.out), "rscore", preds)


if __name__ == "__main__":
    main()
