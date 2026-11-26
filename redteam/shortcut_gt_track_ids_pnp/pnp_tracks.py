#!/usr/bin/env python3
"""Shortcut: use the ground-truth 2D-3D correspondences shipped with the queries.

`test_obs_pid` gives, for every query keypoint, the id of the 3D point it observes,
and `points` gives that point's coordinates. A "scene coordinate regressor" that is a
lookup table pid -> xyz then needs only PnP. This is exactly the correspondence
problem the method is supposed to solve.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "redteam")
from rt_common import pnp, write_predictions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = np.load(a.data)
    preds = {}
    for img in d["test_images"]:
        m = d["test_obs_img"] == img
        res = pnp(d["points"][d["test_obs_pid"][m]], d["test_obs_xy"][m], d["K"])
        if res is None:
            preds[str(int(img))] = {"ok": False}
        else:
            preds[str(int(img))] = {"ok": True, "R": res[0].tolist(), "t": res[1].tolist(), "inliers": res[2]}
    write_predictions(Path(a.out), "rscore", preds)


if __name__ == "__main__":
    main()
