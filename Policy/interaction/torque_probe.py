"""Replay a trusted archived pedal policy with stricter joint torque limits."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from Text2Video.artifacts import write_json

from .evaluate_pedal import evaluate
from .plant import training_signature


def compare_motors(pedal, paper):
    changes = {}
    for name, original in pedal["motors"].items():
        other = paper["motors"][name]
        if original[:30] != other[:30] or original[32:] != other[32:]:
            raise ValueError(f"Multiple motor changes in {name}")
        before = np.array(original[20:22])
        joint = np.array(other[30:32])
        if original[30:32] != [0, 0] or not joint[0] < 0 < joint[1]:
            raise ValueError("Expected the unmodified pedal and O6 joint profiles")
        if joint[0] > before[0] or joint[1] < before[1]:
            changes[name] = {"actuator_Nm": before.tolist(), "joint_Nm": joint.tolist()}
    return changes


def main():
    from . import bin_dynamics

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "data", "pedal", "paper", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    if training_signature(a.checkpoint).exists():
        raise ValueError("Use an archive control without an enforced native profile")
    pedal, paper = [json.loads(p.read_text()) for p in (a.pedal, a.paper)]
    changes = compare_motors(pedal, paper)
    base = bin_dynamics.make_env_cfg

    def make(args):
        cfg = base(args)
        robot = cfg.scene.entities["robot"]
        original = robot.spec_fn

        def capped():
            spec = original()
            for key, entry in changes.items():
                j = spec.joint(key.removeprefix("robot/"))
                j.actfrcrange[:] = entry["joint_Nm"]
                j.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            return spec

        robot.spec_fn = capped
        return cfg

    a.output.mkdir(exist_ok=False, parents=True)
    with patch.object(bin_dynamics, "make_env_cfg", make):
        evaluate(a.checkpoint, a.data, a.output / "evaluation.json", one_step=True)
    observed = json.loads((a.output / "plant.json").read_text())
    for key, vals in pedal["motors"].items():
        if key in changes:
            vals[30:32] = changes[key]["joint_Nm"]
        if observed["motors"][key] != vals:
            raise ValueError(f"Unexpected motor profile for {key}")
    write_json(a.output / "intervention.json", changes)


if __name__ == "__main__":
    main()
