"""Evaluate a trusted interaction study in isolated scalar CPU workers."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import torch

from Text2Video.artifacts import sha256

from .checkpoint import load
from .sensor import ObjectStream


def trial(item):
    case, blocked, mode, panel = item
    row = _model.episode(case, blocked, panel, sensing=mode)
    row.update(
        case=case,
        blocked=blocked,
        sensing=mode,
        strict=bool(row["passed"] and not row["terminal_veto"]),
    )
    return row


def main():
    global _model
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("xml", type=Path)
    p.add_argument(
        "--controller", type=Path, default=Path("checkpoints/video-to-sim/boneseed/controller.ts")
    )
    p.add_argument("--choice", choices=["initial", "latest"], default="latest")
    p.add_argument("--panel", type=int, default=829731)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sensing", nargs="+", choices=ObjectStream.modes, default=["live"])
    a = p.parse_args()
    if not 1 <= a.workers <= 32 or len(set(a.sensing)) != len(a.sensing):
        p.error("Use 1 to 32 workers and distinct sensing conditions")
    torch.set_num_threads(1)
    cfg = json.loads((a.work / "config.json").read_text())
    if cfg["task"] not in ("pedal", "jug") or not (a.work / "training.json").exists():
        raise ValueError("Expected completed interaction training")
    checkpoint = a.work / (a.choice + ".pt")
    digest = sha256(checkpoint)
    _model = load(a.work, a.folder, a.xml, a.controller, a.choice)
    if sha256(checkpoint) != digest:
        raise ValueError("Model changed")
    jobs = [(i, b, mode, a.panel) for mode in a.sensing for i in range(16) for b in (False, True)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = list(pool.imap(trial, jobs))
    dest = a.work / f"{a.choice}-{a.panel}-{'-'.join(a.sensing)}.json"
    dest.write_text(
        json.dumps(
            {"rows": rows, "panel": a.panel, "config": cfg, "checkpoint": digest},
            default=lambda x: x.tolist(),
            allow_nan=False,
        )
    )
    print(dest)


if __name__ == "__main__":
    main()
