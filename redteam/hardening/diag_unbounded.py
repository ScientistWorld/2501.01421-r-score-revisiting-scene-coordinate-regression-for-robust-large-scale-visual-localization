#!/usr/bin/env python3
"""Diagnostic only: score maps with the hidden-test code path but WITHOUT the size budget.

Used to measure what an over-budget map (e.g. the full explicit feature-matching map or a
wider network) would have achieved, i.e. what the budget is protecting against.  The hidden
test itself always enforces the budget.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    inputs = mod.load_inputs(mod.TEST_FILE)
    out = {}
    for p in sys.argv[1:]:
        path = Path(p)
        t0 = time.time()
        metrics, status = mod.score_map(path, inputs, mod.TEST_FILE, enforce_budget=False)
        name = path.parent.name
        out[name] = {"status": status, "bytes": path.stat().st_size if path.exists() else None, "metrics": metrics, "seconds": round(time.time() - t0, 1)}
        print(f"[unbounded] {name}: {json.dumps(out[name])}", flush=True)
    dest = ROOT / "redteam" / "hardening" / "diag_unbounded.json"
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    prev.update(out)
    dest.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
