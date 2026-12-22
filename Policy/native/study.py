"""Matched fixed-budget pedal training and independent closed-loop replay."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from Text2Video.artifacts import pipeline_run

from .bank import verify


def train(args, work):
    from .runtime import Runtime

    verify(args.folder, args.task)
    random.seed(args.seed)
    np.random.seed(args.seed)
    start = time.monotonic()
    loop = Runtime(args, work)
    torch.save({"actor": loop.actor.state_dict(), "updates": 0}, work / "initial.pt")
    loop.run()
    torch.cuda.synchronize()
    if loop.updates != args.updates:
        raise RuntimeError("Incomplete fixed-budget run")
    stats = {
        "seconds": time.monotonic() - start,
        "updates": loop.updates,
        "transitions": loop.it * args.count,
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }
    (work / "training.json").write_text(json.dumps(stats, indent=2))


def evaluate(args):
    from Text2Video.artifacts import sha256

    from .checkpoint import load

    torch.set_num_threads(1)
    work = args.evaluate
    cfg = json.loads((work / "config.json").read_text())
    if cfg["task"] != "pedal":
        raise ValueError("Expected a pedal study")
    checkpoint = work / (args.choice + ".pt")
    digest = sha256(checkpoint)
    if args.choice == "latest" and not (work / "training.json").is_file():
        raise ValueError("Wait for completed training")
    model = load(work, args.folder, args.xml, args.controller, args.choice)
    if sha256(checkpoint) != digest:
        raise ValueError("Checkpoint changed during evaluation")
    rows = []
    for case in range(args.cases):
        for blocked in (False, True):
            row = model.episode(case, blocked, args.panel)
            row.update(
                case=case, blocked=blocked, strict=bool(row["passed"] and not row["terminal_veto"])
            )
            rows.append(row)
        print(case, [r["strict"] for r in rows[-2:]], flush=True)
    result = {"rows": rows, "panel": args.panel, "config": cfg, "checkpoint": digest}
    path = work / f"{args.choice}-{args.panel}-{args.cases}.json"
    path.write_text(json.dumps(result, default=lambda x: x.tolist(), allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("xml", type=Path)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--blind-actor", action="store_true")
    p.add_argument("--blind-dynamics", action="store_true")
    p.add_argument(
        "--controller", type=Path, default=Path("checkpoints/video-to-sim/boneseed/controller.ts")
    )
    p.add_argument(
        "--weights", type=Path, default=Path("checkpoints/policy/e8_boneseed_ckpt_0100000.pt")
    )
    p.add_argument("--evaluate", type=Path, help="Evaluate an existing fixed attempt on CPU")
    p.add_argument("--choice", choices=["initial", "latest"], default="latest")
    p.add_argument("--cases", type=int, default=16)
    p.add_argument("--panel", type=int, default=829731)
    args = p.parse_args()
    if args.evaluate:
        if args.cases < 1:
            p.error("Expected a positive case count")
        return evaluate(args)
    if args.updates < 1:
        p.error("Expected positive actor update count")
    args.task, args.mode = "pedal", "fixed"
    args.count, args.batch = 128, 64
    args.steps = 39 + (5 * args.updates + 1) // 2
    args.warm_start, args.jug_recovery = None, False
    _, run = pipeline_run(args.results, "Press the pedal and release paper", "pedal-study")
    work = run / "policy/native-pedal/intermediate/fixed"
    work.mkdir(parents=True)
    print(work, flush=True)
    manifest = run / "run.json"
    state = json.loads(manifest.read_text())
    state.update(status="training", attempt=str(work.relative_to(run)))
    manifest.write_text(json.dumps(state, indent=2))
    try:
        train(args, work)
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__)
        raise
    else:
        state.update(status="trained_unverified")
    finally:
        manifest.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
