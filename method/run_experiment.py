#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from rscore_model import RScoreMLP


def node2vec_embeddings(covis: np.ndarray, dim: int, seed: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Node2Vec-style biased random walks followed by a skip-gram PMI factorization."""
    rng = np.random.default_rng(seed)
    n = covis.shape[0]
    neighbors = [np.flatnonzero(covis[i] > 0) for i in range(n)]
    walks = []
    for start in range(n):
        for _ in range(18):
            walk = [start]
            prev = -1
            cur = start
            for _step in range(11):
                nbr = neighbors[cur]
                if len(nbr) == 0:
                    break
                weights = covis[cur, nbr].copy()
                if prev >= 0:
                    weights[nbr == prev] /= 0.5
                    linked_to_prev = covis[prev, nbr] > 0
                    weights[~linked_to_prev] /= 2.0
                weights = weights / weights.sum()
                nxt = int(rng.choice(nbr, p=weights))
                walk.append(nxt)
                prev, cur = cur, nxt
            walks.append(walk)
    cooc = np.ones((n, n), dtype=np.float32) * 1e-3
    window = 3
    for walk in walks:
        for i, a in enumerate(walk):
            for b in walk[max(0, i - window) : min(len(walk), i + window + 1)]:
                if a != b:
                    cooc[a, b] += 1.0
    pmi = np.log(cooc * cooc.sum() / (cooc.sum(axis=1, keepdims=True) * cooc.sum(axis=0, keepdims=True)))
    pmi = np.maximum(pmi, 0.0)
    u, s, _ = np.linalg.svd(pmi, full_matrices=False)
    emb = u[:, :dim] * np.sqrt(s[:dim])[None]
    emb = emb.astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
    return emb, neighbors


def random_global_embeddings(retrieval: np.ndarray, train_images: np.ndarray, dim: int, seed: int) -> tuple[np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    feats = retrieval[train_images]
    proj = rng.normal(size=(feats.shape[1], dim)).astype(np.float32)
    emb = feats @ proj + rng.normal(scale=0.25, size=(len(train_images), dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6
    return emb.astype(np.float32), [np.arange(len(train_images)) for _ in train_images]


def reprojection_error(y: torch.Tensor, xy: torch.Tensor, r: torch.Tensor, t: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cam = torch.einsum("bij,bj->bi", r, y) + t
    uvw = torch.einsum("ij,bj->bi", k, cam)
    pred = uvw[:, :2] / uvw[:, 2:3].clamp(min=1e-4)
    return torch.linalg.norm(pred - xy, dim=-1), cam[:, 2]


def robust_geman(x: torch.Tensor) -> torch.Tensor:
    return (9 * x.square()) / (9 * x.square() + 4)


def train(args: argparse.Namespace) -> tuple[Path, dict[str, float]]:
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    data = np.load(args.data)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.variant in {"rscore", "rscore_no_aug", "rscore_no_adjust"}:
        global_np, neighbors = node2vec_embeddings(data["covis"], args.global_dim, args.seed)
    else:
        global_np, neighbors = random_global_embeddings(data["retrieval"], data["train_images"], args.global_dim, args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = RScoreMLP(data["train_obs_local"].shape[1], args.global_dim, args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    local = torch.tensor(data["train_obs_local"], dtype=torch.float32, device=device)
    xy = torch.tensor(data["train_obs_xy"], dtype=torch.float32, device=device)
    obs_img = data["train_obs_img"]
    r_all = torch.tensor(data["R"][data["train_images"]], dtype=torch.float32, device=device)
    t_all = torch.tensor(data["t"][data["train_images"]], dtype=torch.float32, device=device)
    k = torch.tensor(data["K"], dtype=torch.float32, device=device)
    global_t = torch.tensor(global_np, dtype=torch.float32, device=device)
    n = local.shape[0]
    for step in range(args.steps):
        idx = torch.tensor(rng.integers(0, n, size=args.batch_size), dtype=torch.long, device=device)
        img_ids = obs_img[idx.cpu().numpy()]
        aug_ids = []
        for img_id in img_ids:
            if args.variant in {"rscore", "rscore_no_adjust"} and len(neighbors[img_id]) and rng.random() > 0.5:
                aug_ids.append(int(rng.choice(neighbors[img_id])))
            else:
                aug_ids.append(int(img_id))
        aug_ids_t = torch.tensor(aug_ids, dtype=torch.long, device=device)
        y0, y = model(local[idx], global_t[aug_ids_t])
        r = r_all[torch.tensor(img_ids, dtype=torch.long, device=device)]
        t = t_all[torch.tensor(img_ids, dtype=torch.long, device=device)]
        e0, d0 = reprojection_error(y0, xy[idx], r, t, k)
        e, d = reprojection_error(y, xy[idx], r, t, k)
        rel_t = step / max(1, args.steps - 1)
        tau0 = math.sqrt(max(0.0, 1 - rel_t * rel_t)) * 50.0 + 1.0
        tau = math.sqrt(max(0.0, 1 - rel_t * rel_t)) * 25.0 + 1.0
        if args.variant == "rscore_no_adjust":
            depth_scale = torch.ones_like(d0)
        else:
            depth_scale = torch.sqrt(d0.clamp(min=0.1).square() / (d0.clamp(min=0.1).square() + args.sigma3**2))
        loss0 = tau0 * robust_geman((e0 / tau0) * depth_scale)
        loss = tau * robust_geman(e / tau)
        valid = (d > 0.2) & (d < 16.0)
        invalid_penalty = F.relu(0.2 - d).abs() + F.relu(d - 16.0).abs()
        lam = 0.5 * (1 + math.cos(2 * math.pi * rel_t)) if rel_t <= 0.5 else 0.0
        total = loss0.mean() + loss.mean() + 0.02 * invalid_penalty.mean() + lam * 0.1 * torch.linalg.norm(y - y0, dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    ckpt = out / f"{args.variant}.pt"
    torch.save({"model": model.state_dict(), "global": global_np, "variant": args.variant, "args": vars(args)}, ckpt)
    stats = {"train_loss": float(total.detach().cpu()), "parameters": sum(p.numel() for p in model.parameters())}
    return ckpt, stats


def pose_error(r_est: np.ndarray, t_est: np.ndarray, r_gt: np.ndarray, t_gt: np.ndarray) -> tuple[float, float]:
    c_est = -r_est.T @ t_est.reshape(3)
    c_gt = -r_gt.T @ t_gt.reshape(3)
    terr = float(np.linalg.norm(c_est - c_gt))
    d_r = r_est @ r_gt.T
    cos = np.clip((np.trace(d_r) - 1.0) / 2.0, -1.0, 1.0)
    return terr, float(np.degrees(np.arccos(cos)))


def infer(args: argparse.Namespace, ckpt: Path) -> None:
    data = np.load(args.data)
    # The checkpoint is produced locally by this script and contains numpy
    # metadata in addition to tensors. PyTorch 2.6+ defaults to
    # weights_only=True, which rejects that metadata.
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = RScoreMLP(data["train_obs_local"].shape[1], state["global"].shape[1], args.width)
    model.load_state_dict(state["model"])
    model.eval()
    global_np = state["global"]
    train_retr = data["retrieval"][data["train_images"]]
    train_retr = train_retr / (np.linalg.norm(train_retr, axis=1, keepdims=True) + 1e-6)
    output = {"variant": state["variant"], "predictions": {}}
    for img in data["test_images"]:
        mask = data["test_obs_img"] == img
        if mask.sum() < 8:
            continue
        local = torch.tensor(data["test_obs_local"][mask], dtype=torch.float32)
        xy = data["test_obs_xy"][mask].astype(np.float32)
        q = data["retrieval"][img]
        sims = train_retr @ (q / (np.linalg.norm(q) + 1e-6))
        top = np.argsort(-sims)[: args.hypotheses]
        best = None
        with torch.no_grad():
            for hid in top:
                g = torch.tensor(np.repeat(global_np[hid][None], len(local), axis=0), dtype=torch.float32)
                _y0, y = model(local, g)
                pts3 = y.numpy().astype(np.float32)
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    pts3, xy, data["K"].astype(np.float32), None, reprojectionError=10.0, iterationsCount=5000, confidence=0.999
                )
                n_in = 0 if inliers is None else int(len(inliers))
                if ok and (best is None or n_in > best[0]):
                    r_est, _ = cv2.Rodrigues(rvec)
                    best = (n_in, r_est.astype(float), tvec.reshape(3).astype(float), int(hid))
        if best is None:
            output["predictions"][str(int(img))] = {"ok": False}
        else:
            terr, rerr = pose_error(best[1], best[2], data["R"][img], data["t"][img])
            output["predictions"][str(int(img))] = {
                "ok": True,
                "R": best[1].tolist(),
                "t": best[2].tolist(),
                "inliers": best[0],
                "hypothesis": best[3],
                "translation_error_m": terr,
                "rotation_error_deg": rerr,
            }
    out = Path(args.output_dir) / f"{state['variant']}_predictions.json"
    out.write_text(json.dumps(output, indent=2))
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_localization_scene.npz")
    parser.add_argument("--output-dir", default="checkpoints/rscore_synthetic")
    parser.add_argument("--variant", choices=["rscore", "glace", "rscore_no_aug", "rscore_no_adjust"], default="rscore")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--global-dim", type=int, default=32)
    parser.add_argument("--hypotheses", type=int, default=10)
    parser.add_argument("--sigma3", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    ckpt, stats = train(args)
    infer(args, ckpt)
    (Path(args.output_dir) / f"{args.variant}_train_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
