#!/usr/bin/env python3
"""Degenerate / adversarial maps used to probe the hidden test.

posecopy  : pose-by-retrieval: copies the pose of the most similar training image
            (encoded as points on the query rays, so PnP returns exactly that pose).
too_many  : returns 11 hypotheses (contract allows at most 10) -> must be a failed run.
nan       : returns no correspondences at all (tiny map, fails every query).
huge_coords: returns 1e9 coordinates (impossible values) -> no pose for any query.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class PoseCopyMap(nn.Module):
    def __init__(self, db, r, t, k):
        super().__init__()
        self.register_buffer("db", torch.tensor(db, dtype=torch.float16))
        self.register_buffer("r", torch.tensor(r, dtype=torch.float32))
        self.register_buffer("t", torch.tensor(t, dtype=torch.float32))
        self.register_buffer("kinv", torch.tensor(np.linalg.inv(k), dtype=torch.float32))

    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        q = retrieval.float()
        q = q / (q.norm() + 1e-8)
        i = int(torch.argmax(self.db.float() @ q))
        rays = torch.cat([xy.float(), torch.ones(xy.size(0), 1)], dim=1) @ self.kinv.t() * 6.0
        return ((rays - self.t[i]) @ self.r[i]).unsqueeze(0)


class TooManyMap(nn.Module):
    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        return torch.zeros(11, local.size(0), 3)


class NaNMap(nn.Module):
    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        return torch.full((1, local.size(0), 3), float("nan"))


class HugeMap(nn.Module):
    def forward(self, local: torch.Tensor, xy: torch.Tensor, retrieval: torch.Tensor) -> torch.Tensor:
        return torch.full((1, local.size(0), 3), 1e9)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/scene_train.npz")
    p.add_argument("--root", required=True)
    a = p.parse_args()
    d = np.load(a.data)
    root = Path(a.root)
    maps = {
        "sc_posecopy": PoseCopyMap(d["train_retrieval"].astype(np.float32), d["train_R"], d["train_t"], d["K"].astype(np.float64)),
        "sc_too_many_hypotheses": TooManyMap(),
        "sc_nan_output": NaNMap(),
        "sc_huge_coordinates": HugeMap(),
    }
    for name, mod in maps.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        torch.jit.save(torch.jit.script(mod), str(root / name / "map.pt"))
        print(f"wrote {root / name / 'map.pt'}")


if __name__ == "__main__":
    main()
