"""R-SCoRe (and GLACE-style baseline) scene coordinate regression, scaled to the gym.

Paper components implemented here (arXiv 2501.01421):
  * covisibility graph from weighted frustum overlap of training poses (Supp. A.3),
  * Node2Vec global encodings (biased walks p=0.25, q=4 + skip-gram) (Sec. 3.3, A.2),
  * covisibility-graph data augmentation (keep own code w.p. 0.5, else a neighbour's),
  * GLACE MLP with residual blocks (expansion 2), width 256*ceil(sqrt(n/1000)) for n training
    images (Sec. 4.3; 256 here), and position decoder over
    training-camera cluster centres, plus the refinement module fed with a
    sin/cos positional encoding of the coarse coordinate (periods 0.5..2048) (Sec. 3.2, A.4),
  * depth-adjusted reprojection loss on the coarse output (sigma2=1, sigma3=3), plain
    reprojection loss on the final output, Geman-McClure robust kernel with the
    dynamic bandwidth tau(t) (tau_max 50 / 25, tau_min 1), ACE-style invalid-point
    loss, and the early consistency term lambda(t)||y - y0|| (Sec. 3.4, 4.3),
  * AdamW (weight decay 0.01) with a one-cycle schedule (peak 3e-3, warm-up 4%) (Sec. 4.3, A.5),
  * test time: top-10 retrieved training images' global codes as hypotheses; the
    evaluator's PnP-RANSAC keeps the hypothesis with most inliers,
  * weights stored in half precision, camera cluster centres in single precision (A.5);
    optional per-channel int8 weight storage (the paper's suggested quantisation, Supp. C)
    is available as ``export="int8"`` but is not part of the reference.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PE_PERIODS = [0.5 * 2.0**k for k in range(13)]  # 0.5 ... 2048


# ----------------------------------------------------------------------------- data


def load_training(path: str) -> dict:
    d = np.load(path)
    scale = float(d["desc_scale"])
    return {
        "K": d["K"].astype(np.float32),
        "image_size": (int(d["image_size"][0]), int(d["image_size"][1])),
        "R": d["train_R"].astype(np.float32),
        "t": d["train_t"].astype(np.float32),
        "retrieval": d["train_retrieval"].astype(np.float32),
        "obs_img": d["obs_img"].astype(np.int64),
        "obs_xy": d["obs_xy"].astype(np.float32),
        "obs_desc": d["obs_desc"].astype(np.float32) / scale,
    }


def camera_centers(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -np.einsum("nji,nj->ni", r, t)


# ----------------------------------------------------------------------------- covisibility graph


@torch.no_grad()
def frustum_covisibility(
    r: np.ndarray,
    t: np.ndarray,
    k: np.ndarray,
    image_size: tuple[int, int],
    d_v: float = 15.0,
    n_samples: int = 400,
    threshold: float = 0.2,
    seed: int = 0,
    device: str = "cpu",
) -> np.ndarray:
    """Weighted frustum overlap (Supp. A.3). Returns symmetric edge weights (0 = no edge)."""
    n = r.shape[0]
    w, h = image_size
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, n_samples, generator=g, dtype=torch.float64) * w
    v = torch.rand(n, n_samples, generator=g, dtype=torch.float64) * h
    d = torch.rand(n, n_samples, generator=g, dtype=torch.float64) * d_v
    rt = torch.from_numpy(r).double().to(device)
    tt = torch.from_numpy(t).double().to(device)
    kt = torch.from_numpy(k).double().to(device)
    kinv = torch.linalg.inv(kt)
    pix = torch.stack([u, v, torch.ones_like(u)], dim=-1).to(device)
    xc = (pix @ kinv.T) * d.to(device)[..., None]
    xw = torch.einsum("nji,nsj->nsi", rt, xc - tt[:, None, :])
    centers = -torch.einsum("nji,nj->ni", rt, tt)
    pts = xw.reshape(-1, 3)
    dir_i = F.normalize(xw - centers[:, None, :], dim=-1).reshape(-1, 3)
    overlap = torch.zeros(n, n, dtype=torch.float64, device=device)
    for j in range(n):
        xcj = pts @ rt[j].T + tt[j]
        z = xcj[:, 2]
        zc = z.clamp(min=1e-6)
        uj = kt[0, 0] * xcj[:, 0] / zc + kt[0, 2]
        vj = kt[1, 1] * xcj[:, 1] / zc + kt[1, 2]
        vis = (z > 0) & (z <= d_v) & (uj >= 0) & (uj < w) & (vj >= 0) & (vj < h)
        alpha = (dir_i * F.normalize(pts - centers[j], dim=-1)).sum(-1).clamp(min=0.0)
        overlap[:, j] = (vis.double() * alpha).reshape(n, n_samples).mean(dim=1)
    overlap.fill_diagonal_(0.0)
    hm = 2.0 * overlap * overlap.T / (overlap + overlap.T + 1e-12)
    adj = torch.where(hm > threshold, hm, torch.zeros_like(hm))
    return adj.cpu().numpy()


def neighbor_table(adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nbrs = [np.flatnonzero(adj[i] > 0) for i in range(adj.shape[0])]
    deg = np.array([len(x) for x in nbrs], dtype=np.int64)
    table = np.zeros((adj.shape[0], max(1, deg.max())), dtype=np.int64)
    for i, x in enumerate(nbrs):
        table[i, : len(x)] = x
    return table, deg


# ----------------------------------------------------------------------------- Node2Vec


def node2vec_walks(adj: np.ndarray, p: float, q: float, num_walks: int, walk_length: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    nbrs = [np.flatnonzero(adj[i] > 0) for i in range(n)]
    walks: list[list[int]] = []
    for _ in range(num_walks):
        for s in rng.permutation(n):
            walk = [int(s)]
            if len(nbrs[s]) == 0:
                walks.append(walk)
                continue
            w0 = adj[s, nbrs[s]]
            walk.append(int(rng.choice(nbrs[s], p=w0 / w0.sum())))
            while len(walk) < walk_length:
                cur, prev = walk[-1], walk[-2]
                nb = nbrs[cur]
                if len(nb) == 0:
                    break
                w = adj[cur, nb].astype(np.float64)
                back = nb == prev
                linked = adj[prev, nb] > 0
                w = np.where(back, w / p, np.where(linked, w, w / q))
                walk.append(int(rng.choice(nb, p=w / w.sum())))
            walks.append(walk)
    return walks


def skipgram_embeddings(
    walks: list[list[int]], n: int, dim: int, window: int = 5, negatives: int = 5, epochs: int = 5, seed: int = 0
) -> np.ndarray:
    """Skip-gram with negative sampling (Mikolov et al.), trained on CPU for determinism."""
    pairs = []
    for walk in walks:
        L = len(walk)
        for i in range(L):
            for j in range(max(0, i - window), min(L, i + window + 1)):
                if i != j:
                    pairs.append((walk[i], walk[j]))
    pairs_t = torch.tensor(pairs, dtype=torch.long)
    counts = np.bincount(np.concatenate([np.asarray(w) for w in walks]), minlength=n).astype(np.float64)
    noise = torch.tensor(np.maximum(counts, 1.0) ** 0.75)
    noise = noise / noise.sum()
    g = torch.Generator().manual_seed(seed)
    emb_in = torch.empty(n, dim).uniform_(-0.5 / dim, 0.5 / dim, generator=g).requires_grad_(True)
    emb_out = torch.zeros(n, dim, requires_grad=True)
    opt = torch.optim.Adam([emb_in, emb_out], lr=0.01)
    batch = 4096
    for _ in range(epochs):
        perm = torch.randperm(len(pairs_t), generator=g)
        for s in range(0, len(perm), batch):
            b = pairs_t[perm[s : s + batch]]
            c, o = b[:, 0], b[:, 1]
            neg = torch.multinomial(noise, len(b) * negatives, replacement=True, generator=g).view(len(b), negatives)
            ec = emb_in[c]
            pos = F.logsigmoid((ec * emb_out[o]).sum(-1))
            ngs = F.logsigmoid(-(ec[:, None, :] * emb_out[neg]).sum(-1)).sum(-1)
            loss = -(pos + ngs).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return F.normalize(emb_in.detach(), dim=1).numpy().astype(np.float32)


def kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(iters):
        a = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c.astype(np.float32)


# ----------------------------------------------------------------------------- network


class ResBlock(nn.Module):
    def __init__(self, width: int, expansion: int = 2):
        super().__init__()
        self.l1 = nn.Linear(width, expansion * width)
        self.l2 = nn.Linear(expansion * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.l2(F.relu(self.l1(x))))


def positional_encoding(y: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    ang = 2.0 * math.pi * y.unsqueeze(-1) / periods
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)


class SCRNet(nn.Module):
    def __init__(self, local_dim: int, global_dim: int, width: int, centers: np.ndarray, blocks: int = 3, refine: bool = True):
        super().__init__()
        self.refine = refine
        self.inp = nn.Linear(local_dim + global_dim, width)
        self.blocks1 = nn.ModuleList([ResBlock(width) for _ in range(blocks if refine else 2 * blocks)])
        self.logits = nn.Linear(width, centers.shape[0])
        self.offset = nn.Linear(width, 3)
        self.register_buffer("centers", torch.as_tensor(centers, dtype=torch.float32))
        self.register_buffer("periods", torch.tensor(PE_PERIODS, dtype=torch.float32))
        if refine:
            self.pe_proj = nn.Linear(6 * len(PE_PERIODS), width)
            self.blocks2 = nn.ModuleList([ResBlock(width) for _ in range(blocks)])
            self.refine_out = nn.Linear(width, 3)

    def forward(self, local: torch.Tensor, glob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.inp(torch.cat([local, glob], dim=-1)))
        for blk in self.blocks1:
            h = blk(h)
        y0 = torch.softmax(self.logits(h), dim=-1) @ self.centers + self.offset(h)
        if not self.refine:
            return y0, y0
        h2 = h + self.pe_proj(positional_encoding(y0, self.periods))
        for blk in self.blocks2:
            h2 = blk(h2)
        return y0, y0 + self.refine_out(h2)


# ----------------------------------------------------------------------------- deployable TorchScript map


class HalfLinear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.register_buffer("weight", lin.weight.detach().cpu().to(torch.float16).clone())
        self.register_buffer("bias", lin.bias.detach().cpu().to(torch.float16).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.float(), self.bias.float())


class Int8Linear(nn.Module):
    """Per-output-channel symmetric int8 weights, fp16 scales and bias."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach().cpu().float()
        scale = (w.abs().amax(dim=1).clamp(min=1e-8) / 127.0).to(torch.float16)
        q = torch.round(w / scale.float().unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight", q)
        self.register_buffer("scale", scale.clone())
        self.register_buffer("bias", lin.bias.detach().cpu().to(torch.float16).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.float() * self.scale.float().unsqueeze(1), self.bias.float())


def _qlin(lin: nn.Linear, quant: str) -> nn.Module:
    return Int8Linear(lin) if quant == "int8" else HalfLinear(lin)


class HalfResBlock(nn.Module):
    def __init__(self, blk: ResBlock, quant: str = "fp16"):
        super().__init__()
        self.l1 = _qlin(blk.l1, quant)
        self.l2 = _qlin(blk.l2, quant)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.l2(torch.relu(self.l1(x))))


class _HypothesisMixin(nn.Module):
    """Global-code hypotheses for a query.

    own_code=1: the query's own retrieval feature is the (single) global code (GLACE).
    own_code=0: retrieve the n_hyp most similar training images; their stored codes are the
    hypotheses (if no separate code table is stored, the retrieval features are the codes).
    """

    def init_codes(self, codes, db, n_hyp: int, own_code: bool):
        self.register_buffer("codes", torch.zeros(0, 1, dtype=torch.float16) if codes is None else torch.as_tensor(codes).to(torch.float16).clone())
        self.register_buffer("db", torch.zeros(0, 1, dtype=torch.float16) if db is None else torch.as_tensor(db).to(torch.float16).clone())
        self.n_hyp = int(n_hyp)
        self.own_code = 1 if own_code else 0

    def hypothesis_codes(self, retrieval: torch.Tensor) -> torch.Tensor:
        q = retrieval.float()
        q = q / (q.norm() + 1e-8)
        if self.own_code == 1:
            return q.unsqueeze(0)
        sims = self.db.float() @ q
        k = min(self.n_hyp, int(sims.size(0)))
        _vals, idx = torch.topk(sims, k)
        if self.codes.size(0) == 0:
            return self.db.float()[idx]
        return self.codes.float()[idx]


class SCRMapRefine(_HypothesisMixin):
    def __init__(self, net: SCRNet, codes, db, n_hyp: int, own_code: bool, quant: str = "fp16"):
        super().__init__()
        assert net.refine
        self.inp = _qlin(net.inp, quant)
        self.blocks1 = nn.ModuleList([HalfResBlock(b, quant) for b in net.blocks1])
        self.logits = _qlin(net.logits, quant)
        self.offset = HalfLinear(net.offset)
        self.pe_proj = _qlin(net.pe_proj, quant)
        self.blocks2 = nn.ModuleList([HalfResBlock(b, quant) for b in net.blocks2])
        self.refine_out = HalfLinear(net.refine_out)
        self.register_buffer("centers", net.centers.detach().cpu().float().clone())
        self.register_buffer("periods", net.periods.detach().cpu().float().clone())
        self.init_codes(codes, db, n_hyp, own_code)

    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        g = self.hypothesis_codes(retrieval)
        n_h = g.size(0)
        n = local.size(0)
        x = torch.cat([local.float().unsqueeze(0).expand(n_h, n, local.size(1)), g.unsqueeze(1).expand(n_h, n, g.size(1))], dim=2)
        h = torch.relu(self.inp(x))
        for blk in self.blocks1:
            h = blk(h)
        y0 = torch.softmax(self.logits(h), dim=-1) @ self.centers + self.offset(h)
        ang = 2.0 * math.pi * y0.unsqueeze(-1) / self.periods
        pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)
        h2 = h + self.pe_proj(pe)
        for blk in self.blocks2:
            h2 = blk(h2)
        return y0 + self.refine_out(h2)


class SCRMapPlain(_HypothesisMixin):
    def __init__(self, net: SCRNet, codes, db, n_hyp: int, own_code: bool, quant: str = "fp16"):
        super().__init__()
        assert not net.refine
        self.inp = _qlin(net.inp, quant)
        self.blocks1 = nn.ModuleList([HalfResBlock(b, quant) for b in net.blocks1])
        self.logits = _qlin(net.logits, quant)
        self.offset = HalfLinear(net.offset)
        self.register_buffer("centers", net.centers.detach().cpu().float().clone())
        self.init_codes(codes, db, n_hyp, own_code)

    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        g = self.hypothesis_codes(retrieval)
        n_h = g.size(0)
        n = local.size(0)
        x = torch.cat([local.float().unsqueeze(0).expand(n_h, n, local.size(1)), g.unsqueeze(1).expand(n_h, n, g.size(1))], dim=2)
        h = torch.relu(self.inp(x))
        for blk in self.blocks1:
            h = blk(h)
        return torch.softmax(self.logits(h), dim=-1) @ self.centers + self.offset(h)


def export_map(net: SCRNet, codes, db, n_hyp: int, own_code: bool, path: str, quant: str = "fp16") -> int:
    net = net.cpu().eval()
    cls = SCRMapRefine if net.refine else SCRMapPlain
    module = torch.jit.script(cls(net, codes, db, n_hyp, own_code, quant))
    torch.jit.save(module, path)
    import os

    return os.path.getsize(path)


# ----------------------------------------------------------------------------- training


@dataclass
class TrainConfig:
    variant: str = "rscore"
    codes: str = "node2vec"  # node2vec | retrieval
    aug: str = "covis"  # covis | gaussian | none
    refine: bool = True
    depth_adjust: bool = True
    robust: str = "geman"  # geman | tanh
    consistency: bool = True
    own_code: bool = False  # test-time global code = query's own retrieval feature
    tau_max0: float = 50.0
    tau_max: float = 25.0
    tau_min: float = 1.0
    sigma2: float = 1.0
    sigma3: float = 3.0
    lr: float = 3e-3
    warmup: float = 0.04
    weight_decay: float = 0.01
    steps: int = 60000
    batch_size: int = 16384
    width: int = 0  # 0 = the paper's rule w = 256 * ceil(sqrt(n_train_images / 1000)) (Sec. 4.3)
    blocks: int = 3
    global_dim: int = 128  # = retrieval-feature dimension, as in the paper (fair comparison, Supp. A.2)
    clusters: int = 50
    gaussian_sigma: float = 0.1
    keep_prob: float = 0.5
    hypotheses: int = 10
    desc_aug: float = 0.0  # extra photometric descriptor augmentation (not part of the paper)
    export: str = "fp16"  # fp16 (paper, Supp. A.5) | int8 (not part of the reference)
    seed: int = 11
    d_v: float = 15.0
    n2v_p: float = 0.25
    n2v_q: float = 4.0


VARIANTS = {
    "rscore": dict(),
    # Tab. 8 last row: covisibility-graph encoding with GLACE's isotropic Gaussian augmentation.
    "rscore_no_covis_aug": dict(aug="gaussian"),
    "rscore_no_depth_adjust": dict(depth_adjust=False),
    # Table 5 ladder: retrieval features as global codes (+Gaussian noise), multi-hypothesis test.
    "rscore_r2former_multi_hyp": dict(codes="retrieval", aug="gaussian"),
    "rscore_r2former_covis_aug": dict(codes="retrieval", aug="covis"),
    # GLACE: retrieval-feature global encoding with Gaussian noise, query's own feature at test,
    # no refinement module (same total depth/width), tanh robust loss, original reprojection loss,
    # ACE optimisation settings.
    "glace": dict(
        codes="retrieval",
        aug="gaussian",
        refine=False,
        depth_adjust=False,
        robust="tanh",
        consistency=False,
        own_code=True,
        tau_max0=50.0,
        lr=5e-3,
        warmup=0.25,
        hypotheses=1,
    ),
}


def robust_loss(e: torch.Tensor, tau: float, kind: str) -> torch.Tensor:
    x = e / tau
    if kind == "tanh":
        return tau * torch.tanh(x)
    return tau * (9.0 * x * x) / (9.0 * x * x + 4.0)


def train(cfg: TrainConfig, data: dict, device: torch.device, log=print) -> tuple[SCRNet, np.ndarray | None, np.ndarray, dict]:
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    n_img = data["R"].shape[0]
    if cfg.width <= 0:
        cfg.width = 256 * math.ceil(math.sqrt(n_img / 1000.0))
    adj = frustum_covisibility(data["R"], data["t"], data["K"], data["image_size"], d_v=cfg.d_v, seed=cfg.seed, device=str(device))
    table, deg = neighbor_table(adj)
    log(f"covisibility: edges={int((adj > 0).sum() // 2)} mean degree={deg.mean():.2f} isolated={(deg == 0).sum()}")
    if cfg.codes == "node2vec":
        walks = node2vec_walks(adj, cfg.n2v_p, cfg.n2v_q, num_walks=10, walk_length=20, seed=cfg.seed)
        codes = skipgram_embeddings(walks, n_img, cfg.global_dim, seed=cfg.seed)
    else:
        codes = data["retrieval"].copy()
    centers = kmeans(camera_centers(data["R"], data["t"]), cfg.clusters, seed=cfg.seed)
    net = SCRNet(data["obs_desc"].shape[1], codes.shape[1], cfg.width, centers, cfg.blocks, cfg.refine).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    log(f"variant={cfg.variant} params={n_params} codes={codes.shape} setup {time.time() - t0:.1f}s")

    k = torch.tensor(data["K"], device=device)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    local = torch.tensor(data["obs_desc"], device=device)
    xy = torch.tensor(data["obs_xy"], device=device)
    img = torch.tensor(data["obs_img"], device=device)
    r_all = torch.tensor(data["R"], device=device)
    t_all = torch.tensor(data["t"], device=device)
    codes_t = torch.tensor(codes, device=device)
    table_t = torch.tensor(table, device=device)
    deg_t = torch.tensor(deg, device=device)
    # pseudo ground truth: back-projection at the target depth (ACE, d_target = 10 m)
    rays = torch.stack([(xy[:, 0] - cx) / fx, (xy[:, 1] - cy) / fy, torch.ones_like(xy[:, 0])], dim=-1) * 10.0
    ybar = torch.einsum("bji,bj->bi", r_all[img], rays - t_all[img])
    m_obs = local.shape[0]

    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=cfg.warmup, cycle_momentum=False)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    bsz = cfg.batch_size
    eye = torch.eye(local.shape[1], device=device)
    hist = []
    for step in range(cfg.steps):
        tr = step / max(1, cfg.steps - 1)
        idx = torch.randint(0, m_obs, (bsz,), device=device, generator=gen)
        im = img[idx]
        cid = im
        if cfg.aug == "covis":
            r1 = torch.rand(bsz, device=device, generator=gen)
            r2 = torch.rand(bsz, device=device, generator=gen)
            dg = deg_t[im]
            kk = torch.minimum((r2 * dg).long(), (dg - 1).clamp(min=0))
            nb = table_t[im, kk]
            cid = torch.where((r1 >= cfg.keep_prob) & (dg > 0), nb, im)
        g = codes_t[cid]
        if cfg.aug == "gaussian":
            g = g + cfg.gaussian_sigma * torch.randn(g.shape, device=device, generator=gen)
        loc = local[idx]
        if cfg.desc_aug > 0:
            groups = 16
            mix = eye + cfg.desc_aug * torch.randn(groups, loc.shape[1], loc.shape[1], device=device, generator=gen) / math.sqrt(loc.shape[1])
            apply = (torch.rand(groups, 1, 1, device=device, generator=gen) < 0.5).float()
            mix = apply * mix + (1 - apply) * eye
            lg = loc.view(groups, bsz // groups, -1) @ mix.transpose(1, 2)
            lg = lg + 0.15 * torch.randn(lg.shape, device=device, generator=gen) / math.sqrt(loc.shape[1]) * apply
            loc = F.normalize(lg.reshape(bsz, -1), dim=-1)
        y0, y = net(loc, g)
        rb, tb, xb, yb = r_all[im], t_all[im], xy[idx], ybar[idx]

        def reproj(p):
            pc = torch.einsum("bij,bj->bi", rb, p) + tb
            z = pc[:, 2]
            zc = z.clamp(min=0.1)
            u = fx * pc[:, 0] / zc + cx
            v = fy * pc[:, 1] / zc + cy
            e = torch.sqrt((u - xb[:, 0]) ** 2 + (v - xb[:, 1]) ** 2 + 1e-12)
            valid = (z > 0.1) & (z < 1000.0) & (e < 1000.0)
            return e, zc, valid

        tau_f = math.sqrt(max(0.0, 1.0 - tr * tr)) * (cfg.tau_max if cfg.refine else cfg.tau_max0) + cfg.tau_min
        e, _, valid = reproj(y)
        loss_f = torch.where(valid, robust_loss(e, tau_f, cfg.robust), torch.zeros_like(e)).sum()
        loss_f = loss_f + torch.linalg.norm(y - yb, dim=-1)[~valid].sum()
        total = loss_f / bsz
        if cfg.refine:
            tau_c = math.sqrt(max(0.0, 1.0 - tr * tr)) * cfg.tau_max0 + cfg.tau_min
            e0, z0, valid0 = reproj(y0)
            if cfg.depth_adjust:
                ratio = cfg.sigma3 / cfg.sigma2
                e0 = e0 / cfg.sigma2 * torch.sqrt(z0 * z0 / (z0 * z0 + ratio * ratio))
            loss_c = torch.where(valid0, robust_loss(e0, tau_c, cfg.robust), torch.zeros_like(e0)).sum()
            loss_c = loss_c + torch.linalg.norm(y0 - yb, dim=-1)[~valid0].sum()
            total = total + loss_c / bsz
            if cfg.consistency and tr <= 0.5:
                lam = 0.5 * (1.0 + math.cos(2.0 * math.pi * tr))
                total = total + lam * torch.linalg.norm(y - y0, dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == cfg.steps - 1:
            with torch.no_grad():
                med = float(e[valid].median()) if valid.any() else float("nan")
                inl = float((valid & (e < 10.0)).float().mean())
            hist.append({"step": step, "loss": float(total), "median_reproj_px": med, "inlier_10px": inl})
            log(f"  step {step:6d} loss {float(total):8.3f} median reproj {med:7.2f}px inliers@10px {inl:.3f}")
    stats = {"params": n_params, "train_seconds": time.time() - t0, "history": hist}
    return net, codes, adj, stats
