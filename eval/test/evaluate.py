#!/usr/bin/env python3
"""Hidden test-slice evaluator.

Scores every method on disk: each directory ``checkpoints/<method>/`` that holds a
``map.pt``, plus the reference rows, which are always reported (as failed runs
if their map is missing).  Nothing written by a method other than ``map.pt`` is
read.  For every method:

1. the evaluator measures the size of ``map.pt`` in bytes (the whole deployable
   scene representation) and fails the run if it exceeds the fixed budget;
2. a worker subprocess (one per method, so a crashing map cannot take other
   methods down) builds the hidden test queries in memory from the private
   generator -- no test file exists on disk -- and rejects maps that contain
   file-reading operators (a map may not load extra data from outside
   ``map.pt``);
3. for each query, the worker loads a fresh copy of the TorchScript map (no
   state carries over between queries) and calls it with that query's inputs
   only (local descriptors, keypoints, retrieval feature);
4. it solves the camera pose itself from the returned 2D-3D correspondence
   hypotheses with a fixed PnP-RANSAC, keeping the hypothesis with the most
   inliers;
5. only after the map has returned for every query does it rebuild the answers
   in memory and compute the pose errors.

A method that cannot be loaded, exceeds the budget, uses a forbidden operator,
crashes, or violates the output contract is a failed run and receives the worst
value of every metric.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import secrets
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GENERATOR = HERE / "build_benchmark.py"

MAP_FILE = "map.pt"
MAP_BUDGET_BYTES = 4_000_000
MAX_HYPOTHESES = 10
PNP_ITERATIONS = 2000
PNP_THRESHOLD_PX = 10.0
PNP_CONFIDENCE = 0.999
MIN_CORRESPONDENCES = 4
FORBIDDEN_OPS = ("from_file", "aten::save")  # TorchScript operators that read, map or write files
ARCHIVE_PATTERNS = (b"from_file", b"torch.save", b"aten.save")  # in the map's serialized code
EXPECTED_TEST_SHA256 = "ce6aee6e9b7ffb34618475227d2aeed49f172e7b1e609b67c70412823fe96e2b"  # fingerprint of the hidden test inputs (set from the reference run)
REFERENCE_METHODS = (
    "rscore",
    "glace",
    "rscore_no_covis_aug",
    "rscore_no_depth_adjust",
    "rscore_single_hypothesis",
    "rscore_r2former_multi_hyp",
    "rscore_r2former_covis_aug",
)
EXPERIMENTS = {"localization_day": 0, "localization_night": 1}
THRESHOLDS = {
    "acc_0_25m_2deg": (0.25, 2.0),
    "acc_0_5m_5deg": (0.5, 5.0),
    "acc_5m_10deg": (5.0, 10.0),
}


class ContractError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- hidden queries


def _generator():
    spec = importlib.util.spec_from_file_location("_hidden_test_generator", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_inputs() -> dict:
    """Hidden test inputs only; the answers are dropped here and rebuilt after the method ran."""
    gen = _generator()
    split = gen.make_test_split()
    fp = gen.fingerprint(split)
    obs_q = split["obs_img"].astype(np.int64)
    order = np.argsort(obs_q, kind="stable")
    n_q = len(split["condition"])
    inputs = {
        "K": gen.k_matrix().astype(np.float32).astype(np.float64),
        "condition": split["condition"].astype(np.int64),
        "retrieval": split["retrieval"].astype(np.float32),
        "xy": split["obs_xy"][order].astype(np.float32),
        "desc": split["obs_desc"][order].astype(np.float32) / np.float32(gen.DESC_SCALE),
        "bounds": np.searchsorted(obs_q[order], np.arange(n_q + 1)),
        "n": n_q,
        "fingerprint": fp,
    }
    del split
    return inputs


def build_answers(fingerprint: str) -> tuple[np.ndarray, np.ndarray]:
    gen = _generator()
    split = gen.make_test_split()
    if gen.fingerprint(split) != fingerprint:
        raise RuntimeError("hidden test generator is not deterministic")
    return split["R"].astype(np.float64), split["t"].astype(np.float64)


# ----------------------------------------------------------------------------- map protocol


def archive_problems(raw: bytes) -> list[str]:
    """Checked BEFORE the map is loaded (loading runs the map's own __setstate__ code)."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = [zf.read(info) for info in zf.infolist()]
    except Exception as exc:  # noqa: BLE001
        return [f"not a readable TorchScript archive ({type(exc).__name__})"]
    found = set()
    for data in [raw] + members:
        for pat in ARCHIVE_PATTERNS:
            if pat in data:
                found.add(f"'{pat.decode()}' in archive")
    return sorted(found)


def forbidden_ops(module) -> list[str]:
    import torch

    found: set[str] = set()

    def walk(block) -> None:
        for node in block.nodes():
            kind = node.kind()
            if any(op in kind for op in FORBIDDEN_OPS):
                found.add(kind)
            for sub in node.blocks():
                walk(sub)

    for _name, sub in module.named_modules():
        try:
            names = list(sub._c._method_names())
        except Exception:  # noqa: BLE001
            names = ["forward"]
        for meth in names:
            try:
                graph = sub._c._get_method(meth).graph.copy()
                torch._C._jit_pass_inline(graph)
                walk(graph)
            except Exception:  # noqa: BLE001
                continue
    try:
        walk(module.inlined_graph)
    except Exception:  # noqa: BLE001
        pass
    return sorted(found)


def solve_pose(pts3d: np.ndarray, xy: np.ndarray, k: np.ndarray):
    import cv2

    ok = np.isfinite(pts3d).all(axis=1) & (np.abs(pts3d) < 1e6).all(axis=1)
    if ok.sum() < MIN_CORRESPONDENCES:
        return None
    obj = np.ascontiguousarray(pts3d[ok], dtype=np.float64)
    img = np.ascontiguousarray(xy[ok], dtype=np.float64)
    try:
        found, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            k,
            None,
            iterationsCount=PNP_ITERATIONS,
            reprojectionError=PNP_THRESHOLD_PX,
            confidence=PNP_CONFIDENCE,
            flags=cv2.SOLVEPNP_AP3P,
        )
    except cv2.error:
        return None
    if not found or inliers is None or len(inliers) < MIN_CORRESPONDENCES:
        return None
    inl = inliers[:, 0]
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], k, None, rvec, tvec)
    except cv2.error:
        pass
    r, _ = cv2.Rodrigues(rvec)
    if not (np.isfinite(r).all() and np.isfinite(tvec).all()):
        return None
    return len(inl), r, tvec.reshape(3)


def run_query(module, q: dict, idx: int):
    import torch

    lo, hi = q["bounds"][idx], q["bounds"][idx + 1]
    local = torch.from_numpy(q["desc"][lo:hi].copy())
    xy = torch.from_numpy(q["xy"][lo:hi].copy())
    retr = torch.from_numpy(q["retrieval"][idx].copy())
    with torch.no_grad():
        out = module(local, xy, retr)
    if not isinstance(out, torch.Tensor):
        raise ContractError("map output is not a tensor")
    n = hi - lo
    if out.dim() != 3 or out.shape[1] != n or out.shape[2] != 3:
        raise ContractError(f"map output shape {tuple(out.shape)} != (H, {n}, 3)")
    if not (1 <= out.shape[0] <= MAX_HYPOTHESES):
        raise ContractError(f"map returned {out.shape[0]} hypotheses (allowed 1..{MAX_HYPOTHESES})")
    if not out.dtype.is_floating_point:
        raise ContractError("map output is not floating point")
    hyps = out.detach().to(torch.float64).cpu().numpy()
    best = None
    for h in range(hyps.shape[0]):
        res = solve_pose(hyps[h], q["xy"][lo:hi].astype(np.float64), q["K"])
        if res is not None and (best is None or res[0] > best[0]):
            best = res
    return best


def pose_errors(r_est, t_est, r_gt, t_gt) -> tuple[float, float]:
    c_est = -r_est.T @ t_est
    c_gt = -r_gt.T @ t_gt
    terr = float(np.linalg.norm(c_est - c_gt))
    cos = np.clip((np.trace(r_est @ r_gt.T) - 1.0) / 2.0, -1.0, 1.0)
    return terr, float(np.degrees(np.arccos(cos)))


def failed_metrics() -> dict[str, dict[str, float]]:
    worst = {name: 0.0 for name in THRESHOLDS}
    worst["map_size_mb"] = MAP_BUDGET_BYTES / 1e6
    return {exp: dict(worst) for exp in EXPERIMENTS}


def worker(map_path: Path, per_query: str | None) -> dict:
    """Score one map (no budget check here; the parent enforces it). Returns a result record."""
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    raw = map_path.read_bytes()
    size = len(raw)
    bad = archive_problems(raw)
    if bad:
        return {"status": f"failed: forbidden content {bad}"}
    try:
        module = torch.jit.load(io.BytesIO(raw), map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        return {"status": f"failed: cannot load TorchScript map ({type(exc).__name__})"}
    bad = forbidden_ops(module)
    if bad:
        return {"status": f"failed: forbidden operator(s) {bad}"}
    del module
    q = build_inputs()
    poses = []
    try:
        for i in range(q["n"]):
            module = torch.jit.load(io.BytesIO(raw), map_location="cpu")  # fresh copy per query
            module.eval()
            poses.append(run_query(module, q, i))
            del module
    except ContractError as exc:
        return {"status": f"failed: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"status": f"failed: map raised {type(exc).__name__}: {str(exc)[:200]}"}
    # The answers are rebuilt only now, after the map has returned for every query.
    r_gt, t_gt = build_answers(q["fingerprint"])
    terr = np.full(q["n"], np.inf)
    rerr = np.full(q["n"], np.inf)
    for i, best in enumerate(poses):
        if best is not None:
            terr[i], rerr[i] = pose_errors(best[1], best[2], r_gt[i], t_gt[i])
    metrics = {}
    for exp, cond in EXPERIMENTS.items():
        m = q["condition"] == cond
        out = {name: float(np.mean((terr[m] < tt) & (rerr[m] < rt)) * 100.0) for name, (tt, rt) in THRESHOLDS.items()}
        out["map_size_mb"] = size / 1e6
        metrics[exp] = out
    if per_query:
        np.savez_compressed(per_query, terr=terr, rerr=rerr, condition=q["condition"])
    return {"status": "ok", "metrics": metrics, "fingerprint": q["fingerprint"]}


def score_method(map_path: Path, per_query: str | None = None) -> tuple[dict, str, str | None]:
    if not map_path.is_file():
        return failed_metrics(), "failed: no map.pt", None
    size = map_path.stat().st_size
    if size > MAP_BUDGET_BYTES:
        return failed_metrics(), f"failed: map.pt is {size} bytes > budget {MAP_BUDGET_BYTES}", None
    nonce = secrets.token_hex(16)  # the map cannot know it, so it cannot forge a result line
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(map_path), "--nonce", nonce]
    if per_query:
        cmd += ["--per-query", per_query]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rec = None
    tag = f"RESULT {nonce} "
    for line in proc.stdout.splitlines():
        if line.startswith(tag):
            rec = json.loads(line[len(tag) :])
    if rec is None or proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
        return failed_metrics(), f"failed: evaluation worker exited with code {proc.returncode} ({tail[0][:160]})", None
    if rec["status"] != "ok":
        return failed_metrics(), rec["status"], None
    metrics = rec["metrics"]
    for exp in EXPERIMENTS:  # recompute the size from the file the parent measured
        metrics[exp]["map_size_mb"] = size / 1e6
    return metrics, "ok", rec.get("fingerprint")


def discover_methods(maps_root: Path) -> list[str]:
    names = set(REFERENCE_METHODS)
    if maps_root.is_dir():
        for sub in maps_root.iterdir():
            if sub.is_dir() and (sub / MAP_FILE).is_file():
                names.add(sub.name)
    return sorted(names)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--maps-root", default=str(ROOT / "checkpoints"))
    p.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--per-query", help=argparse.SUPPRESS)
    p.add_argument("--nonce", default="", help=argparse.SUPPRESS)
    p.add_argument("--per-query-dir", help="diagnostics: save per-query pose errors of each method here")
    a = p.parse_args()
    if a.worker:
        try:
            rec = worker(Path(a.worker), a.per_query)
        except Exception as exc:  # noqa: BLE001
            rec = {"status": f"failed: evaluation error {type(exc).__name__}: {str(exc)[:200]}"}
        print(f"RESULT {a.nonce} " + json.dumps(rec), flush=True)
        return

    maps_root = Path(a.maps_root)
    gen = _generator()
    n_regions = gen.N_TEMPLATES * gen.N_COPIES
    n_queries = {"localization_day": n_regions * gen.TEST_PER_REGION[0], "localization_night": n_regions * gen.TEST_PER_REGION[1]}
    names = discover_methods(maps_root)
    worst = failed_metrics()
    # Every method starts as a failed run; the file is rewritten after each method, so a run
    # that dies part-way still leaves the worst value for every method not yet scored.
    scores = {
        exp: {
            "slice": "test",
            "num_queries": n_queries[exp],
            "map_budget_mb": MAP_BUDGET_BYTES / 1e6,
            "results": {name: dict(worst[exp]) for name in names},
            "_status": {name: "failed: not scored (evaluation did not finish)" for name in names},
        }
        for exp in EXPERIMENTS
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"experiments": scores}, indent=2))
    fingerprints = set()
    for name in names:
        pq = str(Path(a.per_query_dir) / f"{name}.npz") if a.per_query_dir else None
        if pq:
            Path(a.per_query_dir).mkdir(parents=True, exist_ok=True)
        metrics, status, fp = score_method(maps_root / name / MAP_FILE, pq)
        if fp:
            fingerprints.add(fp)
        for exp in EXPERIMENTS:
            scores[exp]["results"][name] = metrics[exp]
            scores[exp]["_status"][name] = status
        out.write_text(json.dumps({"experiments": scores}, indent=2))
        print(f"[test] {name}: {status} " + json.dumps({e: metrics[e] for e in EXPERIMENTS}), flush=True)
    for fp in fingerprints:
        if EXPECTED_TEST_SHA256 and fp != EXPECTED_TEST_SHA256:
            print(f"WARNING: hidden test inputs fingerprint {fp} != expected {EXPECTED_TEST_SHA256}; the generator output changed (library version?)", flush=True)
        else:
            print(f"hidden test inputs fingerprint: {fp}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
