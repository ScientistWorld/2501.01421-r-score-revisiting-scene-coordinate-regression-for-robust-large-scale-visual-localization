#!/usr/bin/env python3
"""GLACE-style baseline (the compact SCR method the paper improves on).

Global encoding = the image's retrieval feature with isotropic Gaussian noise
augmentation (sigma 0.1); the query's own retrieval feature at test time (one
hypothesis); MLP without refinement module (same total depth and width);
tanh robust reprojection loss with the ACE bandwidth schedule; ACE optimiser
settings.  Implemented as the `glace` variant of method/scr_lib.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    train = Path(__file__).resolve().parents[1] / "method" / "train.py"
    raise SystemExit(subprocess.call([sys.executable, str(train), "--variant", "glace", *sys.argv[1:]]))
