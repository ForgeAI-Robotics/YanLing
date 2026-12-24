"""Rebuild the scalar student from a training attempt without loading a GPU simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from Text2Video.artifacts import sha256, write_json

from .bank import validate_export, verify
from .paired_eval import assess
from .replay import ScalarReplay
from .scene import fixture
from .student import Student


def exported_policy(work, folder, xml, path):
    """Verify an external task export against the receiving run before evaluation."""
    cfg = json.loads((work / "config.json").read_text())
    meta = json.loads(path.with_suffix(".json").read_text())
    index = folder / "staging/index.json"
    task = cfg["task"]
    validate_export(cfg, meta, sha256(index), sha256(xml))
    verify(folder, task)
    model, _, bank = fixture(task, folder, xml, cfg["motor_profile"])
    order = [model.joint(model.actuator_trnid[i, 0]).name for i in range(41)]
    if order != cfg["motor_order"]:
        raise ValueError("Motor order changed")
    student = torch.jit.load(str(path), map_location="cpu").eval()
    student.memsize = meta["memsize"]
    origin = next(item for item in json.loads(index.read_text())["cases"] if item["case"] == 0)
    with np.load(index.parent / origin["records"][0]["motor_path"]) as trace:
        reference = trace["qpos"]
    return ScalarReplay(task, model, bank, student, reference)


def load(work, folder, xml, controller, choice):
    cfg = json.loads((work / "config.json").read_text())
    task = cfg["task"]
    index = folder / "staging/index.json"
    if (
        sha256(controller) != cfg["controller"]
        or sha256(xml) != cfg["xml_sha256"]
        or sha256(index) != cfg["digest"]
    ):
        raise ValueError("Mismatched scene, controller or demonstration bank")
    model, _, bank = fixture(task, folder, xml, cfg["motor_profile"])
    student = Student(
        task, cfg["rank"], folder, controller, bank, jug_recovery=cfg.get("jug_recovery", False)
    )
    student.blind_actor = cfg.get("blind_actor", False)
    student.load_state_dict(torch.load(work / "prior.pt", weights_only=True, map_location="cpu"))
    state = torch.load(work / (choice + ".pt"), weights_only=True, map_location="cpu")
    student.actor.load_state_dict(state["actor"])
    origin = next(item for item in json.loads(index.read_text())["cases"] if item["case"] == 0)
    with np.load(index.parent / origin["records"][0]["motor_path"]) as trace:
        reference = trace["qpos"]
    return ScalarReplay(task, model, bank, student, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("xml", type=Path)
    parser.add_argument(
        "--controller", type=Path, default=Path("checkpoints/video-to-sim/boneseed/controller.ts")
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--exported", type=Path, help="Trusted local TorchScript with JSON sidecar")
    source.add_argument("--choice", choices=["best", "latest"], default="best")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pair-only", action="store_true")
    parser.add_argument("--held-out-stances", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = args.exported or args.work / (args.choice + ".pt")
    evidence = {}
    if args.exported:
        evidence = {
            "exported": str(checkpoint.resolve()),
            "metadata_sha256": sha256(checkpoint.with_suffix(".json")),
            "scene_sha256": sha256(args.xml),
            "bank_sha256": sha256(args.folder / "staging/index.json"),
        }
    digest = sha256(checkpoint)
    replay = (
        exported_policy(args.work, args.folder, args.xml, checkpoint)
        if args.exported
        else load(args.work, args.folder, args.xml, args.controller, args.choice)
    )
    if sha256(checkpoint) != digest:
        raise ValueError("Checkpoint changed while loading")
    replay.held_out_stances = args.held_out_stances
    rows = [
        replay.episode(i, f, args.seed)
        for f, n in [(False, 24), (True, 12)]
        for i in range(1 if args.pair_only else n)
    ]
    label = "pair" if args.pair_only else "panel"
    if args.held_out_stances:
        label += "_held_out_stances"
    dest = args.work / "evaluation" / digest / f"{label}_{args.seed}.json"
    if args.exported:
        dest = dest.parent / evidence["metadata_sha256"] / dest.name
        if sha256(checkpoint.with_suffix(".json")) != evidence["metadata_sha256"]:
            raise ValueError("Export metadata changed during evaluation")
    dest.parent.mkdir(parents=True, exist_ok=True)
    scores = None if args.pair_only else assess(rows)
    write_json(
        dest,
        {
            **evidence,
            "seed": args.seed,
            "sha256": digest,
            "rows": rows,
            "scores": scores,
            "hardware_approved": False,
        },
    )
    print(dest.resolve())


if __name__ == "__main__":
    main()
