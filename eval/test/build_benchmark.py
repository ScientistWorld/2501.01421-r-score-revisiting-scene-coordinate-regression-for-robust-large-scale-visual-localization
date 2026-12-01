#!/usr/bin/env python3
"""Generator of the synthetic aliased-district visual-localization benchmark.

PRIVATE TO THE HIDDEN TEST.  This file (together with its seed) can regenerate
the held-out query poses, so it lives only in ``eval/test/``.  ``build`` writes
the visible part of the benchmark (committed to git):

    data/scene_train.npz          training images (poses, keypoints, descriptors,
                                  image-retrieval features) -- visible to methods
    data/scene_val.npz            visible validation queries with ground truth
                                  (the "train slice" of the gym)

The hidden test queries are never written to disk: ``make_test_split`` builds
them in memory when the hidden test runs (eval/test/evaluate.py).  Query order
in the validation and test splits is shuffled, so a query's index carries no
information about its region or condition.

World model (deliberately richer than a hand-writable rule):

* 16 building regions placed on a 4x4 grid (40 m apart).  They are 4 copies of
  4 building templates (repeated architecture => strong perceptual aliasing).
  Each copy has a random yaw/offset and ~30% of its surface re-textured
  (copy-specific "signage"), which is the only local evidence of which copy
  one is looking at.
* Appearance: every surface location has a 64-D appearance dominated by a
  smooth random field (96 random Fourier components per template, wavelengths
  0.5-4 m) plus a weak point-specific component (repeatable keypoints) or a
  weak random component (non-repeatable detections); a smooth view-dependent
  term and observation noise are added per view.  Local descriptors are
  therefore only weakly distinctive between nearby points: explicit matching
  is ambiguous, while the appearance-to-position map is smooth.
* Detection: each view detects the strongest visible repeatable keypoints
  (noisy strength => partial repeatability) plus non-repeatable surface
  samples.  "Night" views detect fewer repeatable keypoints, apply a random
  per-image photometric transform to the descriptors, and have noisier
  keypoints, descriptors and retrieval features.  Training images are all "day".
* Retrieval features are a fixed random aggregation (NetVLAD-like) of the
  observed local descriptors plus image-level clutter; they carry appearance,
  not position.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SCENE_SEED = 715309842177431905
IMG_W, IMG_H = 640, 480
FOCAL = 525.0
DESC_DIM = 64
RETR_DIM = 128
DESC_SCALE = 254.0
N_TEMPLATES = 4
N_COPIES = 4
GRID = 40.0
RING = 3.0  # width of the ground band around each building (m)
RHO_FACADE = 25.0  # repeatable keypoints per m^2 of facade
RHO_GROUND = 8.0  # repeatable keypoints per m^2 of ground
FIELD_W = 0.8  # weight of the smooth appearance field
POINT_W = 0.2  # weight of the point-specific appearance of repeatable keypoints
NONREP_W = 0.2  # weight of the random appearance of non-repeatable detections
COPY_W = 0.1  # weight of the copy-specific perturbation of shared points
VIEW_W = 0.25  # weight of the view-dependent appearance
DET_NOISE = 0.3  # detection-score noise (controls repeatability)
UNIQUE_SPHERES = 3
TRAIN_PER_REGION = 48
VAL_PER_REGION = (6, 6)  # (day, night)
TEST_PER_REGION = (20, 20)  # (day, night)
CONDITIONS = {
    # name: (repeatable kps, non-repeatable kps, desc noise, photometric mix, px noise, retrieval noise)
    "day": (150, 50, 0.15, 0.0, 0.5, 0.05),
    "night": (90, 60, 0.175, 0.15, 0.75, 0.09),
}


def k_matrix() -> np.ndarray:
    return np.array([[FOCAL, 0.0, IMG_W / 2.0], [0.0, FOCAL, IMG_H / 2.0], [0.0, 0.0, 1.0]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def look_at(center: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - center
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd], axis=0)  # world->camera, OpenCV convention


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


class Field:
    """Smooth random vector field R^3 -> R^dim made of random Fourier components."""

    def __init__(self, rng: np.random.Generator, dim: int, n_comp: int = 96, min_wl: float = 0.5, max_wl: float = 4.0):
        d = rng.normal(size=(n_comp, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        wl = np.exp(rng.uniform(np.log(min_wl), np.log(max_wl), size=n_comp))
        self.freq = d / wl[:, None]
        self.phase = rng.uniform(0.0, 2.0 * np.pi, size=n_comp)
        self.amp = rng.normal(scale=np.sqrt(2.0 / (n_comp * dim)), size=(n_comp, dim))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.cos(2.0 * np.pi * (x @ self.freq.T) + self.phase) @ self.amp


class Template:
    def __init__(self, rng: np.random.Generator):
        self.hx = rng.uniform(3.0, 5.0)
        self.hy = rng.uniform(2.0, 4.0)
        self.hz = rng.uniform(4.0, 7.0)
        self.app = Field(rng, DESC_DIM)
        self.view = [Field(rng, DESC_DIM, n_comp=48, min_wl=1.0, max_wl=6.0) for _ in range(3)]
        self.relief = Field(rng, 1, n_comp=32, min_wl=0.6, max_wl=3.0)
        fx = 2 * self.hy * self.hz
        fy = 2 * self.hx * self.hz
        self.face_area = np.array([fx, fx, fy, fy])
        self.ground_area = (2 * self.hx + 2 * RING) * (2 * self.hy + 2 * RING) - 4 * self.hx * self.hy
        n_f = rng.poisson(self.face_area.sum() * RHO_FACADE)
        n_g = rng.poisson(self.ground_area * RHO_GROUND)
        pf, nf = self.sample_facade(rng, n_f)
        pg, ng = self.sample_ground(rng, n_g)
        self.points = np.concatenate([pf, pg])
        self.normals = np.concatenate([nf, ng])
        self.point_code = rng.normal(size=(len(self.points), DESC_DIM)) / np.sqrt(DESC_DIM)
        self.strength = rng.uniform(size=len(self.points))

    def sample_facade(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        face = rng.choice(4, size=n, p=self.face_area / self.face_area.sum())
        s = rng.uniform(-1.0, 1.0, size=n)
        z = rng.uniform(0.0, self.hz, size=n)
        pts = np.zeros((n, 3))
        nrm = np.zeros((n, 3))
        for f, (axis, sign) in enumerate([(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)]):
            m = face == f
            if axis == 0:
                pts[m, 0] = sign * self.hx
                pts[m, 1] = s[m] * self.hy
            else:
                pts[m, 1] = sign * self.hy
                pts[m, 0] = s[m] * self.hx
            nrm[m, axis] = sign
        pts[:, 2] = z
        relief = np.clip(0.15 * self.relief(pts)[:, 0], -0.3, 0.3)
        pts = pts + nrm * relief[:, None]
        return pts, nrm

    def sample_ground(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        out = []
        need = n
        while need > 0:
            c = np.c_[
                rng.uniform(-self.hx - RING, self.hx + RING, size=2 * need + 16),
                rng.uniform(-self.hy - RING, self.hy + RING, size=2 * need + 16),
            ]
            keep = ~((np.abs(c[:, 0]) < self.hx) & (np.abs(c[:, 1]) < self.hy))
            c = c[keep][:need]
            out.append(c)
            need -= len(c)
        xy = np.concatenate(out) if out else np.zeros((0, 2))
        pts = np.c_[xy, np.zeros(len(xy))]
        nrm = np.tile(np.array([0.0, 0.0, 1.0]), (len(xy), 1))
        return pts, nrm

    def sample_surface(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        total = self.face_area.sum() + self.ground_area
        n_f = rng.binomial(n, self.face_area.sum() / total)
        pf, nf = self.sample_facade(rng, n_f)
        pg, ng = self.sample_ground(rng, n - n_f)
        return np.concatenate([pf, pg]), np.concatenate([nf, ng])

    def occluded(self, cam: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """True where the segment camera->point passes through the building box."""
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        lo = np.array([-self.hx, -self.hy, 0.0]) + 1e-3
        hi = np.array([self.hx, self.hy, self.hz]) - 1e-3
        d = pts - cam[None]
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1 = (lo[None] - cam[None]) / d
        t2 = (hi[None] - cam[None]) / d
        tmin = np.minimum(t1, t2).max(axis=1)
        tmax = np.maximum(t1, t2).min(axis=1)
        return (tmax >= np.maximum(tmin, 0.0)) & (tmin <= 1.0)


class Region:
    def __init__(self, rng: np.random.Generator, tmpl: Template, cell: tuple[int, int]):
        self.tmpl = tmpl
        self.yaw = rng.uniform(0.0, 2.0 * np.pi)
        self.rz = rot_z(self.yaw)
        self.offset = np.array([cell[0] * GRID + rng.uniform(-4, 4), cell[1] * GRID + rng.uniform(-4, 4), 0.0])
        self.app_unique = Field(rng, DESC_DIM)
        centers = tmpl.points[rng.choice(len(tmpl.points), size=UNIQUE_SPHERES, replace=False)]
        radii = rng.uniform(1.3, 2.2, size=UNIQUE_SPHERES)
        self.u_centers, self.u_radii = centers, radii
        pts = tmpl.points
        unique = self.unique_mask(pts)
        shared = FIELD_W * tmpl.app(pts) + POINT_W * tmpl.point_code + COPY_W * rng.normal(size=(len(pts), DESC_DIM)) / np.sqrt(DESC_DIM)
        uniq = FIELD_W * self.app_unique(pts) + POINT_W * rng.normal(size=(len(pts), DESC_DIM)) / np.sqrt(DESC_DIM)
        self.desc = np.where(unique[:, None], uniq, shared)
        self.unique_fraction = float(unique.mean())

    def unique_mask(self, x: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(x[:, None, :] - self.u_centers[None], axis=-1)
        return (d < self.u_radii[None]).any(axis=1)

    def appearance(self, x: np.ndarray) -> np.ndarray:
        return np.where(self.unique_mask(x)[:, None], self.app_unique(x), self.tmpl.app(x))

    def world_pose(self, r_local: np.ndarray, t_local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_w = r_local @ self.rz.T
        t_w = t_local - r_w @ self.offset
        return r_w, t_w


class Retrieval:
    def __init__(self, rng: np.random.Generator):
        self.w = rng.normal(size=(256, DESC_DIM)) / np.sqrt(DESC_DIM)
        self.p = rng.normal(size=(RETR_DIM, 256)) / np.sqrt(256)

    def __call__(self, desc: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
        a = np.maximum(desc @ self.w.T, 0.0).mean(axis=0)
        a /= np.linalg.norm(a) + 1e-12
        g = self.p @ a
        g /= np.linalg.norm(g) + 1e-12
        g = g + noise * rng.normal(size=RETR_DIM) / np.sqrt(RETR_DIM)
        return g / (np.linalg.norm(g) + 1e-12)


def build_world() -> tuple[list[Region], Retrieval]:
    rng = np.random.default_rng(np.random.SeedSequence(SCENE_SEED).spawn(1)[0])
    templates = [Template(rng) for _ in range(N_TEMPLATES)]
    retrieval = Retrieval(rng)
    cells = rng.permutation(N_TEMPLATES * N_COPIES)
    regions = []
    for rid in range(N_TEMPLATES * N_COPIES):
        cell = int(cells[rid])
        regions.append(Region(rng, templates[rid % N_TEMPLATES], (cell % 4, cell // 4)))
    return regions, retrieval


def project(pts: np.ndarray, r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam = pts @ r.T + t
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.c_[FOCAL * cam[:, 0] / z + IMG_W / 2.0, FOCAL * cam[:, 1] / z + IMG_H / 2.0]
    return uv, z


def visible(tmpl: Template, pts: np.ndarray, nrm: np.ndarray, r: np.ndarray, t: np.ndarray, cam: np.ndarray):
    uv, z = project(pts, r, t)
    margin = 8.0
    m = (z > 0.5) & (z < 25.0)
    m &= (uv[:, 0] > margin) & (uv[:, 0] < IMG_W - margin) & (uv[:, 1] > margin) & (uv[:, 1] < IMG_H - margin)
    m &= ((cam[None] - pts) * nrm).sum(axis=1) > 0.0
    g = np.flatnonzero(m & (nrm[:, 2] > 0.5))
    if len(g):
        m[g[tmpl.occluded(cam, pts[g])]] = False
    return m, uv


def sample_camera(rng: np.random.Generator, tmpl: Template, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    rad = max(tmpl.hx, tmpl.hy) + rng.uniform(3.0, 8.0)
    cam = np.array([rad * np.cos(alpha), rad * np.sin(alpha), rng.uniform(1.2, 2.2)])
    target = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(1.0, 0.6 * tmpl.hz)])
    r = look_at(cam, target)
    return r, -r @ cam


def observe(rng: np.random.Generator, region: Region, retrieval: Retrieval, r_l: np.ndarray, t_l: np.ndarray, cond: str):
    k_rep, k_non, d_noise, mix, px_noise, r_noise = CONDITIONS[cond]
    tmpl = region.tmpl
    cam = -r_l.T @ t_l
    vis, uv = visible(tmpl, tmpl.points, tmpl.normals, r_l, t_l, cam)
    ids = np.flatnonzero(vis)
    score = tmpl.strength[ids] + DET_NOISE * rng.normal(size=len(ids))
    ids = ids[np.argsort(-score)[:k_rep]]
    cand, cand_n = tmpl.sample_surface(rng, 12 * k_non + 400)
    cvis, cuv = visible(tmpl, cand, cand_n, r_l, t_l, cam)
    cid = np.flatnonzero(cvis)[:k_non]
    x3 = np.concatenate([tmpl.points[ids], cand[cid]])
    base = np.concatenate(
        [
            region.desc[ids],
            FIELD_W * region.appearance(cand[cid]) + NONREP_W * rng.normal(size=(len(cid), DESC_DIM)) / np.sqrt(DESC_DIM),
        ]
    )
    xy = np.concatenate([uv[ids], cuv[cid]])
    view = normalize_rows(cam[None] - x3)
    vd = sum(view[:, k : k + 1] * tmpl.view[k](x3) for k in range(3))
    desc = base + VIEW_W * vd
    if mix > 0:
        m_img = np.eye(DESC_DIM) + mix * rng.normal(size=(DESC_DIM, DESC_DIM)) / np.sqrt(DESC_DIM)
        desc = desc @ m_img.T
    desc = desc + d_noise * rng.normal(size=desc.shape) / np.sqrt(DESC_DIM)
    desc = normalize_rows(desc)
    xy = xy + px_noise * rng.normal(size=xy.shape)
    order = rng.permutation(len(xy))
    xy, desc = xy[order], desc[order]
    g = retrieval(desc, r_noise, rng)
    q = np.clip(np.round(desc * DESC_SCALE), -127, 127).astype(np.int8)
    return xy.astype(np.float32), q, g.astype(np.float16), len(ids)


def make_split(rng, regions, retrieval, per_region: dict[str, int], stratified: bool, shuffle: bool = False):
    rs, ts, conds, regs, retr = [], [], [], [], []
    o_img, o_xy, o_desc = [], [], []
    n_rep = []
    img = 0
    for rid, region in enumerate(regions):
        jobs = [c for c, n in per_region.items() for _ in range(n)]
        n = len(jobs)
        for i, cond in enumerate(jobs):
            alpha = 2 * np.pi * (i + rng.uniform()) / n if stratified else rng.uniform(0.0, 2 * np.pi)
            r_l, t_l = sample_camera(rng, region.tmpl, alpha)
            xy, q, g, nr = observe(rng, region, retrieval, r_l, t_l, cond)
            r_w, t_w = region.world_pose(r_l, t_l)
            rs.append(r_w)
            ts.append(t_w)
            conds.append(0 if cond == "day" else 1)
            regs.append(rid)
            retr.append(g)
            o_img.append(np.full(len(xy), img, dtype=np.int32))
            o_xy.append(xy)
            o_desc.append(q)
            n_rep.append(nr)
            img += 1
    out = {
        "R": np.asarray(rs, dtype=np.float32),
        "t": np.asarray(ts, dtype=np.float32),
        "condition": np.asarray(conds, dtype=np.int8),
        "region": np.asarray(regs, dtype=np.int16),
        "retrieval": np.asarray(retr, dtype=np.float16),
        "obs_img": np.concatenate(o_img),
        "obs_xy": np.concatenate(o_xy),
        "obs_desc": np.concatenate(o_desc),
        "n_repeatable": np.asarray(n_rep, dtype=np.int32),
    }
    if shuffle:
        # New position k holds old image perm[k]; drawn after every view, so the
        # views themselves are identical to the unshuffled split.
        n = len(out["R"])
        perm = rng.permutation(n)
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n)
        for key in ("R", "t", "condition", "region", "retrieval", "n_repeatable"):
            out[key] = out[key][perm]
        out["obs_img"] = inv[out["obs_img"]].astype(np.int32)
        order = np.argsort(out["obs_img"], kind="stable")
        for key in ("obs_img", "obs_xy", "obs_desc"):
            out[key] = out[key][order]
    return out


def split_rngs() -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    seqs = np.random.SeedSequence(SCENE_SEED).spawn(4)[1:]
    return tuple(np.random.default_rng(s) for s in seqs)  # train, val, test


def make_test_split(regions=None, retrieval=None) -> dict:
    """Hidden test queries (inputs and answers), built in memory only."""
    if regions is None:
        regions, retrieval = build_world()
    rng_test = split_rngs()[2]
    return make_split(rng_test, regions, retrieval, {"day": TEST_PER_REGION[0], "night": TEST_PER_REGION[1]}, stratified=False, shuffle=True)


def fingerprint(split: dict) -> str:
    """sha256 of the query inputs (not the answers) of a split, to detect generator drift."""
    import hashlib

    h = hashlib.sha256()
    for key in ("condition", "retrieval", "obs_img", "obs_xy", "obs_desc"):
        h.update(np.ascontiguousarray(split[key]).tobytes())
    return h.hexdigest()


def build(root: Path) -> None:
    regions, retrieval = build_world()
    rng_train, rng_val, _ = split_rngs()
    train = make_split(rng_train, regions, retrieval, {"day": TRAIN_PER_REGION}, stratified=True)
    val = make_split(rng_val, regions, retrieval, {"day": VAL_PER_REGION[0], "night": VAL_PER_REGION[1]}, stratified=False, shuffle=True)
    test = make_test_split(regions, retrieval)
    common = {
        "K": k_matrix().astype(np.float32),
        "image_size": np.array([IMG_W, IMG_H], dtype=np.int32),
        "desc_scale": np.float32(DESC_SCALE),
    }
    (root / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / "data" / "scene_train.npz",
        **common,
        train_R=train["R"],
        train_t=train["t"],
        train_retrieval=train["retrieval"],
        obs_img=train["obs_img"].astype(np.int16),
        obs_xy=train["obs_xy"],
        obs_desc=train["obs_desc"],
    )
    np.savez_compressed(
        root / "data" / "scene_val.npz",
        **common,
        query_condition=val["condition"],
        query_retrieval=val["retrieval"],
        obs_query=val["obs_img"].astype(np.int32),
        obs_xy=val["obs_xy"],
        obs_desc=val["obs_desc"],
        query_R=val["R"],
        query_t=val["t"],
    )
    print(f"test input fingerprint (sha256): {fingerprint(test)}")
    # Diagnostics (no answers are printed).
    print(f"regions={len(regions)} template points={[len(r.tmpl.points) for r in regions[:N_TEMPLATES]]}")
    print(f"unique fraction per region: {np.round([r.unique_fraction for r in regions], 2).tolist()}")
    for name, s in (("train", train), ("val", val), ("test", test)):
        per = np.bincount(s["obs_img"])
        print(
            f"{name}: images={len(s['R'])} obs={len(s['obs_img'])} kps/img min={per.min()} mean={per.mean():.1f} "
            f"repeatable/img day={s['n_repeatable'][s['condition'] == 0].mean() if (s['condition'] == 0).any() else 0:.1f} "
            f"night={s['n_repeatable'][s['condition'] == 1].mean() if (s['condition'] == 1).any() else 0:.1f}"
        )
    # Retrieval sanity: top-1 training image from the same region?
    tr_g = train["retrieval"].astype(np.float32)
    for name, s in (("val", val), ("test", test)):
        sims = s["retrieval"].astype(np.float32) @ tr_g.T
        top = np.argsort(-sims, axis=1)[:, :10]
        same = train["region"][top] == s["region"][:, None]
        for c, cname in ((0, "day"), (1, "night")):
            m = s["condition"] == c
            print(f"{name} {cname}: top1 same-region={same[m, 0].mean():.2f} any-in-top10={same[m].any(axis=1).mean():.2f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    a = p.parse_args()
    build(Path(a.root))


if __name__ == "__main__":
    main()
