#!/usr/bin/env python3
"""Diagnostic only: score maps with the hidden-test worker but WITHOUT the size budget.

Used to measure what an over-budget map (e.g. the full explicit feature-matching map or a
wider network) would have achieved, i.e. what the budget is protecting against.  The hidden
test itself always enforces the budget (the parent process checks the size before it starts
a worker).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    dest = ROOT / "redteam" / "hardening" / "diag_unbounded.json"
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    for p in sys.argv[1:]:
        path = Path(p)
        name = path.parent.name
        if not path.is_file():
            print(f"[unbounded] {name}: missing {path}", flush=True)
            continue
        t0 = time.time()
        cmd = [sys.executable, str(ROOT / "eval" / "test" / "evaluate.py"), "--worker", str(path), "--nonce", "diag"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        rec = {"status": f"worker exit {proc.returncode}: {proc.stderr.strip()[-200:]}"}
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT diag "):
                rec = json.loads(line[len("RESULT diag ") :])
        rec["bytes"] = path.stat().st_size
        rec["seconds"] = round(time.time() - t0, 1)
        prev[name] = rec
        print(f"[unbounded] {name}: {json.dumps(rec)}", flush=True)
        dest.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
