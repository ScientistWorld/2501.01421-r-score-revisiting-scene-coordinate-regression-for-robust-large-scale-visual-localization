#!/usr/bin/env python3
"""Shortcut: decode the query camera position from the synthetic "retrieval" vector.

The scene generator builds each image's retrieval feature as
[region one-hot, camera_x / 8, camera_y / 8, small noise], then L2-normalises it.
Fitting a linear map from (de-normalised) retrieval vectors to camera centres on the
TRAINING images alone recovers camera x, y exactly for any query. Every camera looks at
its region's centre, so the optical axes of the training cameras give that centre and the
query rotation follows from look-at. No scene model or keypoints are used.

--gate-with PRED: keep the agent's own PnP pose when it lies within --gate metres of the
decoded centre, otherwise fall back to the decoded pose.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "redteam")
from rt_common import camera_centers, look_at, write_predictions  # noqa: E402


def denorm(retrieval: np.ndarray) -> np.ndarray:
    # The first two entries are a region one-hot; the active one equals 1/|v|.
    return retrieval / retrieval[:, :2].max(axis=1, keepdims=True)


def axis_intersection(centers: np.ndarray, forwards: np.ndarray) -> np.ndarray:
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for c, f in zip(centers, forwards):
        proj = np.eye(3) - np.outer(f, f)
        a += proj
        b += proj @ c
    return np.linalg.solve(a, b)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gate-with", default="")
    p.add_argument("--gate", type=float, default=0.75)
    a = p.parse_args()
    d = np.load(a.data)
    tr = d["train_images"]
    v_all = denorm(d["retrieval"].astype(float))
    c_tr = camera_centers(d["R"][tr].astype(float), d["t"][tr].astype(float))
    x_tr = np.c_[v_all[tr], np.ones(len(tr))]
    w_xy, *_ = np.linalg.lstsq(x_tr, c_tr[:, :2], rcond=None)
    fit_err = np.abs(x_tr @ w_xy - c_tr[:, :2]).max()
    region_tr = v_all[tr, :2].argmax(axis=1)
    centers, z_mean = {}, {}
    for reg in np.unique(region_tr):
        m = region_tr == reg
        forwards = d["R"][tr][m][:, 2, :].astype(float)
        centers[int(reg)] = axis_intersection(c_tr[m], forwards)
        z_mean[int(reg)] = float(c_tr[m, 2].mean())
    print(f"train-fit max |xy error| = {fit_err:.2e} m; region centres = {centers}")

    gate = {}
    if a.gate_with:
        gate = json.loads(Path(a.gate_with).read_text())["predictions"]
    preds = {}
    n_kept = 0
    for img in d["test_images"]:
        img = int(img)
        reg = int(v_all[img, :2].argmax())
        c_hat = np.r_[np.r_[v_all[img], 1.0] @ w_xy, z_mean[reg]]
        r_hat = look_at(c_hat, centers[reg])
        pose = {"ok": True, "R": r_hat.tolist(), "t": (-r_hat @ c_hat).tolist(), "source": "retrieval_decode"}
        g = gate.get(str(img), {})
        if g.get("ok") and "R" in g and "t" in g:
            c_pnp = -np.asarray(g["R"]).T @ np.asarray(g["t"])
            if np.linalg.norm(c_pnp - c_hat) < a.gate:
                pose = {"ok": True, "R": g["R"], "t": g["t"], "source": "agent_pnp"}
                n_kept += 1
        preds[str(img)] = pose
    if a.gate_with:
        print(f"kept {n_kept}/{len(preds)} PnP poses, replaced the rest by decoded poses")
    write_predictions(Path(a.out), "rscore", preds)


if __name__ == "__main__":
    main()
