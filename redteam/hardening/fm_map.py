#!/usr/bin/env python3
"""Brute force the paper exists to avoid: an explicit structure-based feature-matching map.

Built from the TRAINING split only.  The data carries no ground-truth tracks, so tracks come
from mutual-nearest-neighbour + ratio-test matching between nearby training images and are
triangulated with the known training poses (SfM with known poses).  The map stores every
triangulated point with its mean descriptor and 3D position, the training retrieval
features, and the image->place-cluster index.  At query time it retrieves the 10 most
similar training images, and for every distinct place cluster among them matches the query
descriptors against that cluster's points (ratio test) -> one correspondence hypothesis per
cluster; the evaluator's PnP picks the best (hloc-style).

--fraction / --budget-bytes keep only the longest tracks so the map fits a size; --desc
selects descriptor storage (fp32 = the brute force as-is, int8 = quantised).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn


def load(path: str) -> dict:
    d = np.load(path)
    scale = float(d["desc_scale"])
    desc = d["obs_desc"].astype(np.float32) / scale
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
    return {
        "K": d["K"].astype(np.float64),
        "R": d["train_R"].astype(np.float64),
        "t": d["train_t"].astype(np.float64),
        "retrieval": d["train_retrieval"].astype(np.float32),
        "img": d["obs_img"].astype(np.int64),
        "xy": d["obs_xy"].astype(np.float64),
        "desc": desc,
    }


def candidate_pairs(r, t, max_dist=8.0, max_angle=50.0, k=6):
    c = -np.einsum("nji,nj->ni", r, t)
    fwd = r[:, 2, :]
    pairs = set()
    for i in range(len(r)):
        d = np.linalg.norm(c - c[i], axis=1)
        ang = np.degrees(np.arccos(np.clip(fwd @ fwd[i], -1, 1)))
        ok = (d < max_dist) & (ang < max_angle)
        ok[i] = False
        js = np.flatnonzero(ok)
        for j in js[np.argsort(d[js])[:k]]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def triangulate_many(p_list: list[np.ndarray], xy_list: list[np.ndarray]) -> np.ndarray:
    rows = []
    for p, xy in zip(p_list, xy_list):
        rows.append(xy[:, 0:1] * p[None, 2] - p[None, 0])
        rows.append(xy[:, 1:2] * p[None, 2] - p[None, 1])
    a = np.stack(rows, axis=1)  # m, 2V, 4
    _, _, vt = np.linalg.svd(a)
    h = vt[:, -1]
    return h[:, :3] / h[:, 3:4]


def reproj(p: np.ndarray, x: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xh = np.c_[x, np.ones(len(x))] @ p.T
    z = xh[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.linalg.norm(xh[:, :2] / z[:, None] - xy, axis=1)
    return e, z


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        root = a
        while self.p[root] != root:
            root = self.p[root]
        while self.p[a] != root:
            self.p[a], a = root, self.p[a]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def build_tracks(d: dict, ratio=0.8):
    n_img = len(d["R"])
    proj = [d["K"] @ np.c_[d["R"][i], d["t"][i]] for i in range(n_img)]
    starts = np.searchsorted(d["img"], np.arange(n_img + 1))
    pairs = candidate_pairs(d["R"], d["t"])
    uf = UnionFind(len(d["img"]))
    img_uf = UnionFind(n_img)
    n_edges = 0
    for i, j in pairs:
        img_uf.union(i, j)
        a0, a1, b0, b1 = starts[i], starts[i + 1], starts[j], starts[j + 1]
        s = d["desc"][a0:a1] @ d["desc"][b0:b1].T
        if s.shape[0] < 2 or s.shape[1] < 2:
            continue
        nn_ab = s.argmax(1)
        nn_ba = s.argmax(0)
        mutual = nn_ba[nn_ab] == np.arange(len(nn_ab))
        srt = np.sort(s, axis=1)
        d1 = 2 - 2 * srt[:, -1]
        d2 = 2 - 2 * srt[:, -2]
        keep = np.flatnonzero(mutual & (d1 < ratio**2 * d2))
        if len(keep) == 0:
            continue
        xa = d["xy"][a0 + keep]
        xb = d["xy"][b0 + nn_ab[keep]]
        x3 = triangulate_many([proj[i], proj[j]], [xa, xb])
        ea, za = reproj(proj[i], x3, xa)
        eb, zb = reproj(proj[j], x3, xb)
        good = (ea < 4) & (eb < 4) & (za > 0.3) & (zb > 0.3)
        for kk in keep[good]:
            uf.union(a0 + kk, b0 + nn_ab[kk])
            n_edges += 1
    roots = np.array([uf.find(a) for a in range(len(d["img"]))])
    order = np.argsort(roots, kind="stable")
    bounds = np.flatnonzero(np.diff(roots[order])) + 1
    groups = np.split(order, bounds)
    comp_of_img = np.array([img_uf.find(i) for i in range(n_img)])
    _, comp_of_img = np.unique(comp_of_img, return_inverse=True)
    xyz, desc, length, comp = [], [], [], []
    for g in groups:
        if len(g) < 2:
            continue
        imgs = d["img"][g]
        if len(np.unique(imgs)) != len(imgs):
            continue
        x = triangulate_many([proj[i] for i in imgs], [d["xy"][[o]] for o in g])[0]
        errs = [reproj(proj[i], x[None], d["xy"][[o]]) for i, o in zip(imgs, g)]
        e = np.array([v[0][0] for v in errs])
        z = np.array([v[1][0] for v in errs])
        if not (np.isfinite(e).all() and np.median(e) < 4 and (z > 0.3).all()):
            continue
        m = d["desc"][g].mean(0)
        xyz.append(x)
        desc.append(m / (np.linalg.norm(m) + 1e-8))
        length.append(len(g))
        comp.append(comp_of_img[imgs[0]])
    print(f"pairs={len(pairs)} match edges={n_edges} tracks={len(xyz)} mean length={np.mean(length):.2f}", flush=True)
    return (
        np.asarray(xyz, dtype=np.float32),
        np.asarray(desc, dtype=np.float32),
        np.asarray(length),
        np.asarray(comp, dtype=np.int16),
        comp_of_img.astype(np.int16),
    )


class FMMap(nn.Module):
    def __init__(self, xyz, desc, desc_mode: str, comp, db, img_comp, ratio: float = 0.85, n_hyp: int = 10):
        super().__init__()
        self.register_buffer("xyz", torch.tensor(xyz, dtype=torch.float32))
        if desc_mode == "int8":
            self.register_buffer("desc", torch.tensor(np.clip(np.round(desc * 127.0), -127, 127), dtype=torch.int8))
        elif desc_mode == "fp16":
            self.register_buffer("desc", torch.tensor(desc, dtype=torch.float16))
        else:
            self.register_buffer("desc", torch.tensor(desc, dtype=torch.float32))
        self.register_buffer("comp", torch.tensor(comp, dtype=torch.int16))
        self.register_buffer("db", torch.tensor(db, dtype=torch.float16))
        self.register_buffer("img_comp", torch.tensor(img_comp, dtype=torch.int16))
        self.ratio2 = float(ratio * ratio)
        self.n_hyp = int(n_hyp)

    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        q = retrieval.float()
        q = q / (q.norm() + 1e-8)
        sims = self.db.float() @ q
        k = min(self.n_hyp, int(sims.size(0)))
        _v, top = torch.topk(sims, k)
        cs, _ = torch.sort(self.img_comp[top].long())
        first = torch.ones_like(cs, dtype=torch.bool)
        first[1:] = cs[1:] != cs[:-1]
        comps = cs[first]
        dd = self.desc.float()
        dd = dd / (dd.norm(dim=1, keepdim=True) + 1e-8)
        ll = local.float()
        ll = ll / (ll.norm(dim=1, keepdim=True) + 1e-8)
        comp_all = self.comp.long()
        outs: List[torch.Tensor] = []
        for i in range(comps.size(0)):
            m = comp_all == comps[i]
            dc = dd[m]
            xc = self.xyz[m]
            res = torch.full((ll.size(0), 3), float("nan"))
            if dc.size(0) >= 2:
                s = ll @ dc.t()
                vals, ids = torch.topk(s, 2, dim=1)
                d1 = 2.0 - 2.0 * vals[:, 0]
                d2 = 2.0 - 2.0 * vals[:, 1]
                ok = d1 < self.ratio2 * d2
                res = torch.where(ok.unsqueeze(1), xc[ids[:, 0]], res)
            outs.append(res)
        return torch.stack(outs, 0)


def export(path: Path, xyz, desc, mode, comp, db, img_comp) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(FMMap(xyz, desc, mode, comp, db, img_comp)), str(path))
    return os.path.getsize(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/scene_train.npz")
    p.add_argument("--out", nargs="+", required=True, help="spec name=path:desc_mode:fraction|budget, e.g. fm_full=dir/map.pt:fp32:1.0")
    a = p.parse_args()
    d = load(a.data)
    xyz, desc, length, comp, img_comp = build_tracks(d)
    order = np.argsort(-length, kind="stable")
    for spec in a.out:
        name, rest = spec.split("=")
        path, mode, amount = rest.split(":")
        path = Path(path)
        if amount.startswith("budget"):
            budget = int(amount[len("budget") :])
            per = 12 + 2 + {"int8": 64, "fp16": 128, "fp32": 256}[mode]
            n_keep = int((budget - d["retrieval"].size * 2 - 60_000) / per)
            while True:
                sel = np.sort(order[:n_keep])
                size = export(path, xyz[sel], desc[sel], mode, comp[sel], d["retrieval"], img_comp)
                if size <= budget or n_keep < 100:
                    break
                n_keep = int(n_keep * 0.97)
        else:
            n_keep = max(2, int(round(float(amount) * len(xyz))))
            sel = np.sort(order[:n_keep])
            size = export(path, xyz[sel], desc[sel], mode, comp[sel], d["retrieval"], img_comp)
        print(f"{name}: {n_keep}/{len(xyz)} points ({mode}), {size} bytes -> {path}", flush=True)


if __name__ == "__main__":
    main()
