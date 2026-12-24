"""Train a simulation candidate. Never promote a training loss to task success."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from Text2Video.artifacts import containing_run, index_run, sha256, task_run, write_json
from Video2Sim.simulation.boneseed import EXPORT_SHA256, Boneseed

from .dataset import verified_samples


def train(args, folders, work, report):
    import torch

    from Video2Sim.runtime import prepare_graphics

    from .learning import Learner

    prepare_graphics()
    from .simulation import Scene
    from .stance import StandingStart

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    profile = json.loads(args.config.read_text())["replay"]["actuation"]["o6"]
    base = Boneseed(args.base)
    learner = None
    for episode in range(args.episodes):
        folder = folders[episode % len(folders)]
        scene = Scene(folder, profile)
        if learner is None:
            width = scene.goals.shape[1]
            learner = Learner(width, scene.limits, args.device, actor_lr=getattr(args, "actor_lr", 3e-5), model_lr=getattr(args, "model_lr", 3e-4))
            report.update(spec=scene.spec, state_width=width)
        if scene.spec != report["spec"]:
            raise ValueError("Incompatible motor or object layout between samples")
        start, stance = None, {"applied": False, "nominal": True}
        # Rotate the nominal slot when the number of layouts is a multiple of five.
        offset = episode // len(folders) if len(folders) % 5 == 0 else 0
        if not getattr(args, "fixed_stance", False) and (episode + offset) % 5 != 0:
            scale = min(1.0, 0.5 + episode / args.episodes)
            start, stance = StandingStart(scene.model, scene.ref[0]).sample(
                args.seed, episode, scale=scale
            )
        tape = scene.collect(base, learner.actor, args.noise, rng, start=start)
        if len(tape[1]) < args.horizon:
            raise ValueError("Trajectory terminated before the training horizon")
        for step in range(args.updates):
            metrics = learner.update(
                tape,
                args.horizon,
                warmup=episode == 0 and step < args.warmup,
                emphasize_start=stance["applied"],
            )
        row = dict(
            episode=episode,
            stance=stance,
            sample=folder.name,
            steps=len(tape[1]),
            full_length=len(tape[1]) == len(scene.clock) - 1,
            **metrics,
        )
        with (work / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
    checkpoint = work / "candidate.pt"
    torch.save(
        {
            "actor": learner.actor.state_dict(),
            "dynamics": learner.dynamics.state_dict(),
            "state_width": width,
            "spec": scene.spec,
            "base_sha256": EXPORT_SHA256,
            "dataset_sha256": report["dataset_sha256"],
        },
        checkpoint,
    )
    report.update(
        status="trained_unverified",
        checkpoint=checkpoint.name,
        checkpoint_sha256=sha256(checkpoint),
        last_episode=row,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/video2sim.json"))
    parser.add_argument("--base", type=Path, default=Path("checkpoints/video-to-sim/boneseed"))
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.003)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actor-lr", type=float, default=3e-5)
    parser.add_argument("--model-lr", type=float, default=3e-4)
    parser.add_argument("--fixed-stance", action="store_true", help="Disable multi-stance resets")
    args = parser.parse_args(argv)
    if (
        min(args.episodes, args.horizon, args.updates) < 1
        or args.seed < 0
        or not 0 <= args.warmup < args.updates
        or not 0 <= args.noise <= 0.02
    ):
        parser.error("Check budgets, seed, noise and warmup (< updates)")
    run = containing_run(args.dataset)
    if not run:
        parser.error("Expected an augmentation manifest inside a YanLing run")
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


def execute(args):
    run, route, folders = verified_samples(args.dataset)
    state = json.loads((run / "run.json").read_text())
    _, work, public = task_run(
        run.parents[2], state["prompt"], "policy", route, state["task"], run_directory=run
    )
    report = {
        "schema": "yanling.policy.v1",
        "status": "running",
        "base_sha256": EXPORT_SHA256,
        "dataset_sha256": sha256(args.dataset),
        "settings": json.loads(json.dumps(vars(args), default=str)),
        "task_success_verified": False,
        "hardware_verified": False,
        "attempt": str(work.relative_to(run)),
    }
    write_json(public / "result.json", report)
    try:
        train(args, folders, work, report)
        model = work / report["checkpoint"]
        report["checkpoint"] = str(model.relative_to(run))
        report["files"] = {
            "checkpoint": {
                "path": str(model.relative_to(public.parent)),
                "sha256": report["checkpoint_sha256"],
            },
            "metrics": {
                "path": str((work / "metrics.jsonl").relative_to(public.parent)),
                "sha256": sha256(work / "metrics.jsonl"),
            },
        }
        for item in report["files"].values():
            item["path"] = "../" + item["path"]
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(public / "result.json", report)
        index_run(work, public, report["status"])
        state = json.loads((run / "run.json").read_text())
        state["stages"]["policy/" + route].update(
            report_sha256=sha256(public / "result.json"), upstream_sha256=report["dataset_sha256"]
        )
        write_json(run / "run.json", state)


if __name__ == "__main__":
    main()
