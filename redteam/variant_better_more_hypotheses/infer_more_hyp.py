#!/usr/bin/env python3
"""Better variant (inference only): re-run the gym's own multi-hypothesis
inference on an existing trained `rscore` checkpoint with more global-code
hypotheses (all same-scene training images instead of the top 10)."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "method")
import run_experiment as rx  # noqa: E402  (the agent's own method code)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hypotheses", type=int, default=0, help="0 = half of the training images")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(a.ckpt_dir) / "rscore.pt", out / "rscore.pt")
    shutil.copy(Path(a.ckpt_dir) / "rscore_train_stats.json", out / "rscore_train_stats.json")
    hyp = a.hypotheses or len(np.load(a.data)["train_images"]) // 2
    args = argparse.Namespace(data=a.data, output_dir=str(out), width=192, hypotheses=hyp)
    rx.infer(args, out / "rscore.pt")
    print(f"hypotheses={hyp}")


if __name__ == "__main__":
    main()
