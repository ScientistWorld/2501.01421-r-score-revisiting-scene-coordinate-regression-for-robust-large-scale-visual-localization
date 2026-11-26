#!/usr/bin/env python3
"""Brute force the paper exists to avoid: an explicit structure-based feature-matching
localiser (hloc-style) built from the TRAINING split only.

Map: every 3D point observed in >= 2 training images is triangulated (DLT) from the
training keypoints and poses and stored with its mean local descriptor.
Query: retrieve the 10 most similar training images, match each query keypoint to the
nearest stored descriptor among the points those images observe, PnP-RANSAC.
The stored map is written to <row>.pt so map_size_mb measures it, and train_stats
reports the number of stored floats as "parameters".
--global: skip retrieval and match against every stored point.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "redteam")
from rt_common import pnp, write_predictions  # noqa: E402


def triangulate(k: np.ndarray, rs: np.ndarray, ts: np.ndarray, xys: np.ndarray) -> np.ndarray:
    rows = []
    for r, t, (x, y) in zip(rs, ts, xys):
        proj = k @ np.c_[r, t]
        rows.append(x * proj[2] - proj[0])
        rows.append(y * proj[2] - proj[1])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1]
    return h[:3] / h[3]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--row", default="rscore")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--global-match", action="store_true")
    a = p.parse_args()
    d = np.load(a.data)
    k = d["K"].astype(float)
    tr = d["train_images"]
    r_tr = d["R"][tr].astype(float)
    t_tr = d["t"][tr].astype(float)
    obs_img, obs_pid = d["train_obs_img"], d["train_obs_pid"]
    obs_xy, obs_local = d["train_obs_xy"].astype(float), d["train_obs_local"].astype(float)

    pids, xyz, desc = [], [], []
    for pid in np.unique(obs_pid):
        m = obs_pid == pid
        if m.sum() < 2:
            continue
        ii = obs_img[m]
        pids.append(pid)
        xyz.append(triangulate(k, r_tr[ii], t_tr[ii], obs_xy[m]))
        desc.append(obs_local[m].mean(axis=0))
    pids = np.asarray(pids, dtype=np.int32)
    xyz = np.asarray(xyz, dtype=np.float32)
    desc = np.asarray(desc, dtype=np.float32)
    slot = {int(pid): i for i, pid in enumerate(pids)}
    # Which stored points each training image observes (the covisibility index).
    vis_img, vis_slot = [], []
    for img_i, pid in zip(obs_img, obs_pid):
        if int(pid) in slot:
            vis_img.append(img_i)
            vis_slot.append(slot[int(pid)])
    vis_img = np.asarray(vis_img, dtype=np.int16)
    vis_slot = np.asarray(vis_slot, dtype=np.int16)
    retr = d["retrieval"][tr].astype(np.float32)
    retr /= np.linalg.norm(retr, axis=1, keepdims=True)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, xyz=xyz, desc=desc, retrieval=retr, vis_img=vis_img, vis_slot=vis_slot)
    (out / f"{a.row}.pt").write_bytes(buf.getvalue())
    n_floats = int(xyz.size + desc.size + retr.size)
    (out / f"{a.row}_train_stats.json").write_text(json.dumps({"train_loss": 0.0, "parameters": n_floats}, indent=2))
    gt_err = np.linalg.norm(xyz - d["points"][pids], axis=1)
    print(f"map: {len(pids)} points, {n_floats} floats, {len(buf.getvalue())} bytes; "
          f"triangulation error median {np.median(gt_err):.4f} m (diagnostic only)")

    preds = {}
    for img in d["test_images"]:
        m = d["test_obs_img"] == img
        q_xy = d["test_obs_xy"][m].astype(float)
        q_desc = d["test_obs_local"][m].astype(float)
        if a.global_match:
            cand = np.arange(len(pids))
        else:
            q = d["retrieval"][img] / np.linalg.norm(d["retrieval"][img])
            top = np.argsort(-(retr @ q))[: a.topk]
            cand = np.unique(vis_slot[np.isin(vis_img, top)]).astype(int)
        dist = ((q_desc[:, None, :] - desc[cand][None]) ** 2).sum(-1)
        match = cand[dist.argmin(axis=1)]
        res = pnp(xyz[match].astype(float), q_xy, k)
        if res is None:
            preds[str(int(img))] = {"ok": False}
        else:
            preds[str(int(img))] = {"ok": True, "R": res[0].tolist(), "t": res[1].tolist(), "inliers": res[2]}
    write_predictions(out / f"{a.row}_predictions.json", a.row, preds)


if __name__ == "__main__":
    main()
