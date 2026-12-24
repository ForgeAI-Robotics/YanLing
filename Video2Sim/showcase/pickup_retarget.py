"""Adapt InterAct corrected OMOMO to YanLing body and O6 retargeting."""

import json
import os
from pathlib import Path

import numpy as np

from ..contracts import validate_motion
from ..retargeting import body, fingers
from .pickup_sources import SOURCES, prepare


def source_motion(name, root, event):
    folder = root / "omomo_correct_v2" / "sequences_canonical" / SOURCES[name][1]
    ix = slice(event["start"], event["stop"])
    with (
        np.load(folder / "human.npz") as human,
        np.load(folder / "object.npz") as obj,
        np.load(event["path"]) as labels,
    ):
        poses = human["poses"][ix]
        translation = human["trans"][ix]
        beta = human["betas"][:10]
        gender = str(human["gender"])
        delta = np.linalg.norm(obj["trans"][ix] - labels["motion"][ix, -3:], axis=1)
    n = len(poses)
    hands = poses[:, 66:].reshape(n, 2, 45)
    if np.max(delta) > 0.003 or np.any(np.max(np.ptp(hands, axis=0), axis=1) < 0.04):
        raise ValueError("Check InterAct version, finger articulation and object timeline")
    return validate_motion(
        {
            "time_s": np.arange(n) / 30.0,
            "translation": translation,
            "root_axis_angle": poses[:, :3],
            "body_axis_angle": poses[:, 3:66],
            "hand_axis_angle": hands,
            "hand_observed": np.ones((n, 2), bool),
            "hand_model": "smplx_native",
            "hand_provenance": "InterAct OMOMO corrected v2",
            "betas": beta,
            "gender": gender,
            "up_axis": "y",
        }
    )


def solve(name):
    import mujoco as mj

    settings = json.loads(Path("config/video2sim.json").read_text())
    work = Path(os.environ["T"])
    work.mkdir(parents=True, exist_ok=True)
    prepare(name)
    dest = work / "mainline" / name
    dest.mkdir(parents=True, exist_ok=True)
    event = json.loads((work / f"{name}_source.json").read_text())
    motion = source_motion(name, Path(os.environ["SD"]), event)
    np.savez_compressed(dest / "human_motion.npz", **motion)
    root = Path("checkpoints/video-to-sim/retarget/g1_o6").resolve()
    resources = {k: Path(v).resolve() for k, v in settings["models"].items()}
    resources["frozen_correspondence"] = {"path": root / "slots.npz", "robot_name": "unitree_g1_o6"}
    robot = Path(settings["robot"]).absolute()
    # Reuse the calibrated neutral body shape associated with the frozen surface map.
    with np.load(root / "template.npz") as template:
        canonical = {**motion, "betas": template["betas"], "gender": str(template["gender"])}
    result = body.retarget(
        canonical, resources, robot, settings["retarget"], dest / "04_body_retarget", dest / "cache"
    )
    hands = dest / "05_hand_retarget"
    hands.mkdir(exist_ok=True)
    q, error = fingers.fit(
        motion,
        mj.MjModel.from_xml_path(str(robot)),
        result["qpos"],
        resources["mano"],
        hands / "robot_hands.npz",
        smplx_dir=resources["smplx"],
    )
    print(name, q.shape, np.median(error), flush=True)


if __name__ == "__main__":
    import sys

    solve(sys.argv[1])
