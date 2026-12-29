"""Read a prepared reference bundle without a registry of recordings or lab paths."""

import json
import math
import os
from pathlib import Path

from Text2Video.artifacts import containing_run, sha256
from Text2Video.settings import ROOT
from Video2Sim.simulation.boneseed import WEIGHTS_SHA256

from .events import grasp_start

BASE = ROOT / "checkpoints/policy/e8_boneseed_ckpt_0100000.pt"
ADAPTERS = ("pedal", "jug", "bag", "panel")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset():
    return load(Path(os.environ["YANLING_POLICY_DATASET"]))


def bind(path):
    path = path.resolve(strict=True)
    if path.name != "policy.json" or containing_run(path) is None:
        raise ValueError("Expected policy.json inside an existing pipeline run")
    info = load(path)
    if info.get("schema") != "yanling.policy.v1" or info.get("adapter") not in ADAPTERS:
        raise ValueError("Expected yanling.policy.v1 and a supported interaction adapter")
    os.environ["YANLING_POLICY_DATASET"] = str(path)
    return info["adapter"]


def check_motion(path, task, grasp):
    """Validate the tensors used for 50 Hz simulation before allocating GPU memory."""
    import numpy as np

    with np.load(path, allow_pickle=False) as clip:
        n = len(clip["joint_pos"])
        if n < {"panel": 166, "bag": 146}.get(task, 16) or n > 900:
            raise ValueError(f"Invalid motion length in {path.name}")
        if clip["fps"].size != 1 or clip["fps"].item() != 50:
            raise ValueError("Expected references resampled to 50 Hz")
        names = clip["body_names"]
        if names.ndim != 1 or not len(names) or len(set(names.tolist())) != len(names):
            raise ValueError("Expected unique body names")
        shapes = {"joint_pos": (n, 29), "joint_vel": (n, 29), "hand": (n, 44)}
        for field, width in (("pos", 3), ("quat", 4), ("lin_vel", 3), ("ang_vel", 3)):
            shapes["body_" + field + "_w"] = (n, len(names), width)
        if task == "pedal":
            shapes.update(bin_pose=(7,), hinges=(n, 4), paper=(n, 13), grasp=(n,), press=(n,))
        else:
            shapes.update(
                hand_targets=(n, 12),
                object_pose=(7,),
                target=(n, 2 if task == "panel" else 13),
                contact=(n,),
            )
            if not clip["contact"].any():
                raise ValueError("Missing contact phase")
            if task == "bag":
                if not isinstance(grasp, dict):
                    raise ValueError("Missing grasp event")
                grasp_start(grasp, n - 1)
        for key, shape in shapes.items():
            value = clip[key]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} tensor in {path.name}")


def describe(data, task, *, grasp=None):
    """Build the index after upstream motor replay. Never generate verification evidence."""
    if task not in ADAPTERS:
        raise ValueError("Unsupported interaction adapter")
    meta = load(data / "manifest.json")
    if len(set(meta["hand_names"])) != 22 or len(meta["hand_names"]) != 22:
        raise ValueError("Expected 22 distinct hand joints")
    clips = sorted(data.glob("*.npz"))
    if not clips or [p.name for p in clips] != [
        f"reference_{i:04d}.npz" for i in range(len(clips))
    ]:
        raise ValueError("Expected contiguous reference files starting at reference_0000.npz")
    names = ["manifest.json", "independent.json", "robot.xml"]
    if task == "pedal":
        if len(clips) != 51:
            raise ValueError("The disposal evaluation uses 51 references")
        names.extend(["bin.xml", "paper.xml"])
    else:
        dt = meta.get("timestep")
        if (
            meta.get("task") != task
            or type(dt) not in (float, int)
            or not 0 < dt <= 0.02
            or not math.isfinite(0.02 / dt)
            or abs(round(0.02 / dt) * dt - 0.02) > 1e-9
        ):
            raise ValueError("Mismatched scene adapter or physics clock")
        pairs = meta.get("pairs")
        if not isinstance(pairs, list) or not all(isinstance(p, dict) for p in pairs):
            raise ValueError("Expected a list of contact pair definitions")
        servo = meta.get("servo")
        for key in ("kp", "kd", "effort_limit_nm"):
            value = servo.get(key) if isinstance(servo, dict) else None
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value < 0
                or (key != "kd" and value == 0)
            ):
                raise ValueError(f"Invalid hand servo parameter {key}")
        names.append("target.xml")
    audit = load(data / "independent.json")
    if not (
        audit["passed"] is True
        and audit["independent"] is True
        and audit["tracker_loaded"] is False
        and not audit["veto"]
        and 0 <= audit["max_state_velocity_error"] < 1e-7
    ):
        raise ValueError("An accepted independent motor replay is required")
    for path in clips:
        check_motion(path, task, grasp)
    files = {name: sha256(data / name) for name in names + [p.name for p in clips]}
    result = {"schema": "yanling.policy.v1", "adapter": task, "files": files}
    if task == "bag":
        result["grasp"] = grasp
    return result


def resolve_inputs(task):
    index = Path(os.environ["YANLING_POLICY_DATASET"])
    owner = containing_run(index)
    data = index.parent
    info = dataset()
    if owner is None or info != describe(data, task, grasp=info.get("grasp")):
        raise ValueError("Changed training inputs or missing run")
    if sha256(BASE) != WEIGHTS_SHA256:
        raise ValueError("Unexpected BONES-SEED initialization")
    inputs = {**info["files"], "policy.json": sha256(index), "base_actor": WEIGHTS_SHA256}
    return owner / "policy/interaction/intermediate/native-course", data, inputs
