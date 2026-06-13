#!/usr/bin/env python3
"""GLACE-style compact SCR baseline entry point.

This baseline keeps the same scene-coordinate-regression architecture used by
the reproduction runner, but uses retrieval-derived global codes with Gaussian
noise instead of covisibility graph embeddings and graph-neighbor augmentation.
"""

from __future__ import annotations

import subprocess
import sys


def main() -> None:
    cmd = [sys.executable, "method/run_experiment.py", "--variant", "glace", *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
