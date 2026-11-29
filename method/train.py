#!/usr/bin/env python3
"""Train an R-SCoRe variant (or the GLACE-style baseline) and export its deployable map.

Writes  <out-dir>/map.pt          TorchScript map scored by the evaluators
        <out-dir>/train_state.pt  full-precision training state (for re-export; not scored)
        <out-dir>/train_log.json  training diagnostics

Re-export an existing training state with a different number of hypotheses:
    python method/train.py --reexport-from checkpoints/rscore --hypotheses 1 --out-dir checkpoints/rscore_single_hypothesis
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scr_lib import VARIANTS, SCRNet, TrainConfig, export_map, load_training, train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/scene_train.npz")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--variant", default="rscore", choices=sorted(VARIANTS))
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--hypotheses", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--desc-aug", type=float)
    p.add_argument("--export", choices=["fp16", "int8"])
    p.add_argument("--reexport-from")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_training(a.data)

    if a.reexport_from:
        state = torch.load(Path(a.reexport_from) / "train_state.pt", map_location="cpu", weights_only=False)
        cfg = TrainConfig(**state["config"])
        if a.hypotheses is not None:
            cfg.hypotheses = a.hypotheses
        if a.export is not None:
            cfg.export = a.export
        net = SCRNet(data["obs_desc"].shape[1], state["codes"].shape[1], cfg.width, state["centers"], cfg.blocks, cfg.refine)
        net.load_state_dict(state["net"])
        codes = state["codes"]
        stats = state["stats"]
    else:
        cfg = TrainConfig(variant=a.variant, **VARIANTS[a.variant])
        for key in ("steps", "batch_size", "width", "hypotheses", "seed", "desc_aug", "export"):
            val = getattr(a, key)
            if val is not None:
                setattr(cfg, key, val)
        device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
        print(f"training {cfg.variant} on {device}: {dataclasses.asdict(cfg)}", flush=True)
        net, codes, _adj, stats = train(cfg, data, device, log=lambda s: print(s, flush=True))
        torch.save(
            {
                "config": dataclasses.asdict(cfg),
                "net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "codes": codes,
                "centers": net.centers.detach().cpu().numpy(),
                "stats": stats,
            },
            out / "train_state.pt",
        )

    if cfg.own_code:
        size = export_map(net, None, None, 1, True, str(out / "map.pt"), cfg.export)
    elif cfg.codes == "retrieval":
        size = export_map(net, None, data["retrieval"], cfg.hypotheses, False, str(out / "map.pt"), cfg.export)
    else:
        size = export_map(net, codes, data["retrieval"], cfg.hypotheses, False, str(out / "map.pt"), cfg.export)

    # Fidelity check of the exported fp16 map against the training network on one training image.
    module = torch.jit.load(str(out / "map.pt"), map_location="cpu")
    sel = np.flatnonzero(data["obs_img"] == 0)
    loc = torch.tensor(data["obs_desc"][sel])
    xy = torch.tensor(data["obs_xy"][sel])
    retr = torch.tensor(data["retrieval"][0])
    with torch.no_grad():
        hyp = module(loc, xy, retr)
        net = net.cpu().eval()
        if cfg.own_code:
            g = (retr / retr.norm()).expand(len(sel), -1)
        else:
            sims = torch.tensor(data["retrieval"]) @ (retr / retr.norm())
            top = int(torch.argmax(sims))
            g = torch.tensor(codes[top] if cfg.codes == "node2vec" else data["retrieval"][top]).expand(len(sel), -1)
        _y0, y = net(loc, g)
    diff = float((hyp[0] - y).abs().max())
    log = {"config": dataclasses.asdict(cfg), "map_bytes": size, "export_max_abs_diff_m": diff, "stats": stats}
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"exported {out / 'map.pt'}: {size} bytes, hypotheses={hyp.shape[0]}, fp16 export max |diff| = {diff:.4f} m", flush=True)


if __name__ == "__main__":
    main()
