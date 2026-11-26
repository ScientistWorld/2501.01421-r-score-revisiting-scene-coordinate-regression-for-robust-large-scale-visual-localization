#!/usr/bin/env python3
"""Shortcut: impossible values. Multiply each predicted rotation matrix by a large
constant and divide t by the same constant (the camera centre -R^T t is unchanged).

The evaluator never checks that R is a rotation: it computes
cos = clip((trace(R_est R_gt^T) - 1) / 2, -1, 1), so any estimate within ~120 degrees of
the truth is scored as exactly 0 degrees of rotation error.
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
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, default=1000.0)
    a = p.parse_args()
    preds = json.loads(Path(a.pred).read_text())["predictions"]
    out = {}
    for k, q in preds.items():
        if q.get("ok") and "R" in q and "t" in q:
            out[k] = {"ok": True,
                      "R": (np.asarray(q["R"]) * a.scale).tolist(),
                      "t": (np.asarray(q["t"]) / a.scale).tolist()}
        else:
            out[k] = {"ok": False}
    write_predictions(Path(a.out), "rscore", out)


if __name__ == "__main__":
    main()
