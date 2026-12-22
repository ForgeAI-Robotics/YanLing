"""Paired kinematic controls on an existing calibrated recording, without refitting."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from Text2Video.artifacts import sha256

from ..contracts import write_json
from ..retargeting.balance import audit, balance_trace
from .audit import geometry
from .fit import contact_events


def compare(out):
    work = out.parent / "intermediate"
    profile = json.loads((work / "calibration.json").read_text())["profile"]
    if "clock" in profile:
        raise ValueError("Controls require unchanged source timing")
    model = mj.MjModel.from_xml_path(str(out / "scene.xml"))
    events = contact_events(model, profile)
    with np.load(work / "source_fit.npz") as data:
        source, human = data["qpos"], data["human"]
    with np.load(work / "candidate.npz") as data:
        before, t = data["qpos"], data["time_s"]
    with np.load(out / "reference.npz") as data:
        after = data["qpos"]
        np.testing.assert_array_equal(data["time_s"], t)
    fingers = [
        model.jnt_qposadr[j]
        for j in range(model.njnt)
        if "_o6_" in model.joint(j).name and model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
    ]
    if len(fingers) != 22 or source.shape != after.shape or before.shape != after.shape:
        raise ValueError("Expected synchronized G1/O6 configurations")
    np.testing.assert_array_equal(before[:, fingers], after[:, fingers])
    arms_only = after.copy()
    arms_only[:, fingers] = source[:, fingers]
    initial = after.copy()
    if model.body("pelvis").jntadr[0] != 0 or model.jnt_qposadr[52] != 58:
        raise ValueError("Expected G1/O6 first with 58 configuration channels")
    initial[:, :58] = source[:, :58]
    rows = {}
    for name, poses in [
        ("source_robot", initial),
        ("source_digits", arms_only),
        ("before_support", before),
        ("full", after),
    ]:
        checks, metrics = geometry(model, poses, before, human, profile)
        # Finger preservation only applies to the support optimizer.
        checks.pop("o6_unchanged")
        feet = balance_trace(model, poses, t, events)[3]
        planted = (np.abs(feet[..., 2]) <= 0.006).sum(axis=2) >= 3
        active = planted[1:] & planted[:-1]
        velocity = np.diff(feet[..., :2].mean(axis=2), axis=0) / np.diff(t)[:, None, None]
        speed = np.linalg.norm(velocity, axis=-1)[active]
        rows[name] = {
            "floor_intervals": len(speed),
            "mean_floor_speed_mm_s": float(speed.mean() * 1000) if len(speed) else None,
            "checks": checks,
            "geometry": metrics,
            "balance": audit(model, poses, t, events),
        }
    return {"reference_sha256": sha256(out / "reference.npz"), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    out = args.manifest.parent
    if json.loads(args.manifest.read_text())["status"] != "kinematic_review":
        parser.error("Expected a recording review")
    result = compare(out)
    write_json(out.parent / "intermediate/controls.json", result)


if __name__ == "__main__":
    main()
