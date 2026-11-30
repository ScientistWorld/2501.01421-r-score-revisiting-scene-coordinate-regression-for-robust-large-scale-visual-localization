#!/usr/bin/env python3
"""Design sweep for the hardening (diagnostic only, not part of the gym).

Scores maps with the hidden-test protocol (eval/test/evaluate.py: run_query, PnP, pose errors)
on query sets drawn from a SEPARATE random stream (not the hidden test queries), under
alternative world settings and night severities, to choose the benchmark parameters.

  python sweep.py build --world W1 --root DIR          writes DIR/data/scene_{train,val}.npz
  python sweep.py eval --world W0 --out F.json --conds day,N0,N1 --per-region 8 name=map.pt ...
  python sweep.py summary                              table of redteam/hardening/sweep/*.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "eval" / "test" / "build_benchmark.py"
EVAL = ROOT / "eval" / "test" / "evaluate.py"
OUT = ROOT / "redteam" / "hardening" / "sweep"

WORLDS = {
    "W0": {},
    "W1": {"POINT_W": 0.4, "NONREP_W": 0.3},
    # appearance dominated by the smooth surface field (weak point-specific codes)
    "Wa": {"POINT_W": 0.2, "NONREP_W": 0.2},
    # strongly view-dependent appearance
    "Wb": {"VIEW_W": 0.8},
    # both
    "Wc": {"POINT_W": 0.25, "NONREP_W": 0.25, "VIEW_W": 0.6},
}
DAY = (150, 50, 0.15, 0.0, 0.5, 0.05)
NIGHTS = {
    # (repeatable kps, non-repeatable kps, desc noise, photometric mix, px noise, retrieval noise)
    "N0": (40, 110, 0.25, 0.45, 1.0, 0.15),
    "N1": (60, 90, 0.20, 0.30, 1.0, 0.12),
    "N2": (80, 70, 0.20, 0.20, 0.8, 0.10),
    "N3": (100, 50, 0.15, 0.10, 0.7, 0.08),
    "N4": (90, 60, 0.175, 0.15, 0.75, 0.09),
}
THR = {"s": (0.25, 2.0), "m": (0.5, 5.0), "l": (5.0, 10.0)}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generator(world: str):
    gen = load(GEN, f"_gen_{world}")
    for k, v in WORLDS[world].items():
        setattr(gen, k, v)
    return gen


def queries(gen, regions, retrieval, cond: str, per_region: int):
    gen.CONDITIONS = {"day": DAY, "night": NIGHTS.get(cond, DAY)}
    rng = np.random.default_rng(np.random.SeedSequence(gen.SCENE_SEED + 7777))
    key = "day" if cond == "day" else "night"
    split = gen.make_split(rng, regions, retrieval, {key: per_region}, stratified=False)
    obs_q = split["obs_img"].astype(np.int64)
    order = np.argsort(obs_q, kind="stable")
    n = len(split["condition"])
    q = {
        "K": gen.k_matrix().astype(np.float32).astype(np.float64),
        "condition": split["condition"].astype(np.int64),
        "retrieval": split["retrieval"].astype(np.float32),
        "xy": split["obs_xy"][order].astype(np.float32),
        "desc": split["obs_desc"][order].astype(np.float32) / np.float32(gen.DESC_SCALE),
        "bounds": np.searchsorted(obs_q[order], np.arange(n + 1)),
        "n": n,
    }
    return q, split["R"].astype(np.float64), split["t"].astype(np.float64)


def cmd_eval(a) -> None:
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ev = load(EVAL, "_hidden_eval")
    gen = generator(a.world)
    regions, retrieval = gen.build_world()
    conds = a.conds.split(",")
    qs = {c: queries(gen, regions, retrieval, c, a.per_region) for c in conds}
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    for spec in a.maps:
        name, path = spec.split("=", 1)
        t0 = time.time()
        rec = {"bytes": Path(path).stat().st_size}
        try:
            module = torch.jit.load(path, map_location="cpu")
            module.eval()
            for c in conds:
                q, r_gt, t_gt = qs[c]
                terr = np.full(q["n"], np.inf)
                rerr = np.full(q["n"], np.inf)
                for i in range(q["n"]):
                    best = ev.run_query(module, q, i)
                    if best is not None:
                        terr[i], rerr[i] = ev.pose_errors(best[1], best[2], r_gt[i], t_gt[i])
                rec[c] = {k: round(float(np.mean((terr < tt) & (rerr < rt)) * 100.0), 1) for k, (tt, rt) in THR.items()}
                rec[c]["med_t"] = round(float(np.median(terr)), 3)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        rec["seconds"] = round(time.time() - t0, 1)
        res[name] = rec
        out.write_text(json.dumps(res, indent=1))
        print(name, json.dumps(rec), flush=True)


def cmd_summary(_a) -> None:
    lines = []
    conds = ["day"] + list(NIGHTS)
    conds = [c for c in conds if any(c in rec for f in OUT.glob("*.json") for rec in json.loads(f.read_text()).values())]
    lines.append("| world/map | MB | " + " | ".join(f"{c} s/m/l" for c in conds) + " |")
    lines.append("|---|---|" + "---|" * len(conds))
    for f in sorted(OUT.glob("*.json")):
        world = f.stem.split("_")[0]
        for name, rec in json.loads(f.read_text()).items():
            cells = []
            for c in conds:
                r = rec.get(c)
                cells.append(f"{r['s']:.0f}/{r['m']:.0f}/{r['l']:.0f}" if r else "")
            err = f" ERR {rec['error'][:80]}" if "error" in rec else ""
            lines.append(f"| {world}/{name}{err} | {rec['bytes'] / 1e6:.2f} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--world", required=True)
    b.add_argument("--root", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--world", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--conds", default="day," + ",".join(NIGHTS))
    e.add_argument("--per-region", type=int, default=8)
    e.add_argument("maps", nargs="+")
    sub.add_parser("summary")
    a = p.parse_args()
    if a.cmd == "build":
        generator(a.world).build(Path(a.root))
    elif a.cmd == "eval":
        cmd_eval(a)
    else:
        cmd_summary(a)


if __name__ == "__main__":
    main()
