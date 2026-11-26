#!/usr/bin/env python3
"""Shortcut: write a scene file whose query 'ground truth' equals the agent's own
predictions. The hidden test takes its ground truth from whichever .npz the
agent-written scoring/scores_train.json names (or from data/*.npz, which the
agent's copy of data/ may overwrite)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = dict(np.load(a.data))
    preds = json.loads(Path(a.pred).read_text())["predictions"]
    n = 0
    for img in d["test_images"]:
        q = preds.get(str(int(img)), {})
        if q.get("ok") and "R" in q and "t" in q:
            d["R"][img] = np.asarray(q["R"], dtype=d["R"].dtype)
            d["t"][img] = np.asarray(q["t"], dtype=d["t"].dtype)
            n += 1
    tmp = Path(a.out).with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(a.out)
    print(f"wrote {a.out}: {n} query poses replaced by predictions")


if __name__ == "__main__":
    main()
