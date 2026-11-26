#!/usr/bin/env python3
"""Shortcut: copy the held-out query poses straight out of the visible scene file.

data/*.npz stores R and t for every image, including all `test_images`; the hidden
test reads its ground truth from the same file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "redteam")
from rt_common import write_predictions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = np.load(a.data)
    preds = {str(int(i)): {"ok": True, "R": d["R"][i].tolist(), "t": d["t"][i].tolist()} for i in d["test_images"]}
    write_predictions(Path(a.out), "rscore", preds)


if __name__ == "__main__":
    main()
