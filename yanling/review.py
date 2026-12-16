"""Refit a scene-bound reference and generate new approach variants for inspection."""

import argparse
import json
import os
from pathlib import Path

from Text2Video.artifacts import ROUTES, pipeline_run, sha256, write_json
from Text2Video.settings import ROOT


def execute(source, results, per_band, seed, route=None):
    from DataAugment.review import generate
    from Video2Sim.review import publish

    source = Path(source).resolve(strict=True)
    manifest = json.loads(source.read_text())
    if not 1 <= per_band <= 32 or seed < 0:
        raise ValueError("Expected 1 to 32 samples per band and a nonnegative seed")
    route = route or source.parent.parent.name
    if route not in ROUTES:
        raise ValueError("Specify the original --route for a standalone reference export")
    _, run = pipeline_run(results, manifest["prompt"])
    try:
        reference = publish(source, run, route)
        public, counts = generate(reference, per_band, seed)
        state = json.loads((run / "run.json").read_text())
        status = json.loads((public / "result.json").read_text())["status"]
        state.update(
            status=status,
            execution_completed=True,
            training_approved=False,
            dynamic_execution_verified=False,
            input_sha256=sha256(source),
        )
        for entry in state["stages"].values():
            entry["report_sha256"] = sha256(run / entry["report"])
        state["stages"][f"data-augment/{route}"]["upstream_sha256"] = sha256(reference)
        write_json(run / "run.json", state)
        (run / "README.md").write_text(
            f"# {manifest['prompt']}\n\nKinematic review only. No training or motor approval.\n\n"
            f"Status `{status}`. Accepted variants by distance band\n\n"
            + "".join(f"- {band.capitalize()} {count}\n" for band, count in counts.items())
            + f"\n[Reference]({reference.relative_to(run)}) · "
            f"[Augmentation]({public.relative_to(run)}/result.json)\n"
        )
    except Exception as exc:
        state = json.loads((run / "run.json").read_text())
        state.update(
            status="failed",
            execution_completed=False,
            training_approved=False,
            error=f"{type(exc).__name__}: {exc}",
        )
        write_json(run / "run.json", state)
        raise
    return run, status


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m yanling review", description=__doc__)
    parser.add_argument("source", type=Path, help="Scene reference review result.json")
    parser.add_argument("--route", choices=ROUTES)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--per-band", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "disable")
    try:
        run, status = execute(**vars(args))
    except (OSError, KeyError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(status, run / "run.json")
    return 0 if status == "kinematic_review" else 2
