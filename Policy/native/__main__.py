"""Check paired demonstrations or run a native online simulation experiment."""

import argparse
import json
from pathlib import Path

from Text2Video.artifacts import containing_run, index_run, sha256, task_run, write_json

from .bank import WIDTH, verify


def artifacts(work, checkpoint):
    return {
        key: {
            "path": str(
                Path("..")
                / path.relative_to(next(d for d in work.parents if d.name.startswith("native-")))
            ),
            "sha256": sha256(path),
        }
        for key, path in (
            ("checkpoint", checkpoint),
            ("prior", work / "prior.pt"),
            ("configuration", work / "config.json"),
        )
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "smoke", "pilot", "train"])
    parser.add_argument("task", choices=WIDTH)
    parser.add_argument("folder", type=Path, help="Task folder containing staging/index.json")
    parser.add_argument("--xml", type=Path)
    parser.add_argument(
        "--controller", type=Path, default=Path("checkpoints/video-to-sim/boneseed/controller.ts")
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("checkpoints/policy/e8_boneseed_ckpt_0100000.pt"),
    )
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=768)
    parser.add_argument("--steps", type=int, default=6040)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", type=Path)
    parser.add_argument(
        "--warm-start", type=Path, help="Compatible best.pt or latest.pt from this task"
    )
    parser.add_argument("--validator", type=Path)
    parser.add_argument(
        "--jug-recovery", action="store_true", help="Blend the calibrated missed-grasp return"
    )
    parser.add_argument("--fixed-stance", action="store_true", help="Disable multi-stance resets")
    args = parser.parse_args(argv)
    if args.jug_recovery and (args.task != "jug" or args.mode == "check"):
        parser.error("--jug-recovery requires jug smoke or train")
    _, records, _, digest = verify(args.folder, args.task)
    report = {
        "task": args.task,
        "bank_sha256": digest,
        "episodes": len(records),
        "transitions": sum(len(r["native_action"]) for r in records),
        "hardware_approved": False,
        "status": "motor_bank_verified",
    }
    if args.mode == "check":
        print(json.dumps(report))
        return
    if not args.xml or args.count < 5 or args.batch < 1 or args.steps < 42:
        parser.error("Provide --xml, at least five environments and a valid training budget")
    validate = None
    if args.mode == "smoke":
        args.steps = 42
    elif args.mode == "pilot":
        args.steps = 64  # ten actor updates after prefill, no panel-based selection
    elif args.validator:
        if not args.validator.is_file():
            parser.error("Full training requires an independent paired validator")
        from .validation import Validator

        validate = Validator(args.validator.resolve())
    args.run = args.run or containing_run(args.folder / "staging/index.json")
    if args.run:
        meta = json.loads((args.run / "run.json").read_text())
        root, prompt, name = args.run.resolve().parents[2], meta["prompt"], meta["task"]
    else:
        root, prompt, name = Path("results"), f"Native {args.task} control", None
    _, work, public = task_run(
        root, prompt, "policy", "native-" + args.task, name, run_directory=args.run
    )
    print(work, flush=True)
    report.update(status="failed", mode=args.mode, work=str(work.relative_to(public.parent)))
    try:
        from .runtime import Runtime

        loop = Runtime(args, work, validate)
        loop.run()
        checkpoint = work / ("latest.pt" if args.mode != "train" else "best.pt")
        report.update(
            files=artifacts(work, checkpoint),
            checkpoint_sha256=sha256(checkpoint),
            status="trained_unverified" if args.mode == "train" else f"{args.mode}_only",
            updates=loop.updates,
            config=loop.spec,
        )
    finally:
        write_json(public / "result.json", report)
        index_run(work, public, report["status"])
    print(json.dumps(report))


if __name__ == "__main__":
    main()
