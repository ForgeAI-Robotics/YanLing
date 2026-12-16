"""Replay new G1 motion commands with the frozen BONES-SEED 100k export."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..artifacts import sha256
from .g1 import CONTROL_HZ, JOINT_NAMES, body_motors, rotation

WEIGHTS_SHA256 = "0527bab674556f48eaa7d3a27d650d1d14986019fc982d8acecbf6da75bc5ea6"
EXPORT_SHA256 = "94e3140bfd65e478c8d728eb2279ec75bbf47fad6e1c8bc54ba4d06051ad78e5"


def boneseed_motors(joint_names=JOINT_NAMES, *, profile="boneseed"):
    """Return fresh BONES gains and torque caps in the requested 29-motor order."""
    if profile not in ("boneseed", "native_pd"):
        raise ValueError(f"Unknown BONES motor profile: {profile}")
    names = tuple(joint_names)
    if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
        raise ValueError("Expected a permutation of the G1 body joint names")
    _, kp, kd, effort = body_motors()
    for i, name in enumerate(JOINT_NAMES):
        if "ankle" in name or name in ("waist_roll_joint", "waist_pitch_joint"):
            effort[i] = 35
        if "wrist_pitch" in name or "wrist_yaw" in name:
            kp[i] = 0.002181 * (20 * np.pi) ** 2
            kd[i] = 0.002181 * 80 * np.pi
            effort[i] = 13.4
        if profile == "native_pd":
            # Match the compiled 100K tracker gains only. Keep the replay torque caps.
            if "hip_pitch" in name:
                kp[i], kd[i] = 40.17923863450712, 2.557889775413375
            if "wrist_pitch" in name or "wrist_yaw" in name:
                kp[i], kd[i] = 16.77832748089279, 1.06814150219
    order = [JOINT_NAMES.index(name) for name in names]
    return kp[order], kd[order], effort[order]


def goal_windows(position, orientation, joints, default):
    """Implement the native MotionLibrary's ten consecutive 68-value frames."""
    angular = (orientation[:-1].inv() * orientation[1:]).as_rotvec() * CONTROL_HZ
    velocity = np.diff(position, axis=0) * CONTROL_HZ
    joint_velocity = np.diff(joints, axis=0) * CONTROL_HZ
    # Extract heading from the world projection of the local forward axis.
    forward = orientation.as_matrix()[:, :, 0]
    yaw = Rotation.from_euler("z", np.arctan2(forward[:, 1], forward[:, 0])[:, None])
    position_velocity = yaw.inv().apply(np.vstack([velocity, np.zeros(3)]))
    gravity = orientation.inv().apply(np.broadcast_to([0, 0, -1], position.shape))
    features = np.column_stack(
        [
            joints - default,
            np.vstack([joint_velocity, np.zeros(29)]),
            gravity,
            np.vstack([angular, np.zeros(3)]),
            position_velocity,
            position[:, 2],
        ]
    )
    indexes = np.minimum(np.arange(len(position))[:, None] + np.arange(10), len(position) - 1)
    return features[indexes].reshape(-1, 680).astype(np.float32)


class Boneseed:
    def __init__(self, bundle, *, motor_profile="boneseed"):
        import torch

        folder = Path(bundle)
        manifest = json.loads((folder / "manifest.json").read_text())
        export = folder / "controller.ts"
        if (
            manifest["weights_sha256"] != WEIGHTS_SHA256
            or sha256(export) != EXPORT_SHA256
            or set(manifest["joint_names"]) != set(JOINT_NAMES)
            or len(manifest["joint_names"]) != 29
            or [
                manifest[key]
                for key in ("motion_hz", "history_frames", "history_width", "goal_width")
            ]
            != [50, 10, 93, 680]
        ):
            raise ValueError("Unexpected BONES-SEED export or observation contract")
        self.torch = torch
        self.controller = torch.jit.load(str(export), map_location="cpu").eval()
        self.native = np.array([JOINT_NAMES.index(name) for name in manifest["joint_names"]])
        self.kp, self.kd, self.effort = boneseed_motors(profile=motor_profile)

    def __call__(self, model, qpos, times, servo):
        from .g1 import MotorReplay

        return MotorReplay(model, self, qpos, times, servo)

    def create_tracking(self, qpos, times, clock, root, addresses, velocities):
        torch = self.torch
        root_position = np.stack(
            [np.interp(clock, times, qpos[:, j]) for j in range(root, root + 3)], axis=1
        )
        joints = np.stack(
            [np.interp(clock, times, qpos[:, j]) for j in addresses[self.native]], axis=1
        )
        orientation = Slerp(times, rotation(qpos[:, root + 3 : root + 7]))(clock)
        goals = torch.from_numpy(
            goal_windows(root_position, orientation, joints, self.controller.default_pos.numpy())
        )
        velocity_addresses = velocities[self.native]
        scene_order = np.argsort(self.native)
        previous = torch.zeros(1, 29)
        history = torch.zeros(10, 1, 93)

        def target(frame, data, twist):
            nonlocal previous, history
            state = np.r_[
                data.qpos[root : root + 7],
                data.qpos[addresses[self.native]],
                data.qvel[twist : twist + 6],
            ]
            state = torch.from_numpy(
                np.r_[state, data.qvel[velocity_addresses]].astype(np.float32)
            )[None]
            with torch.inference_mode():
                previous, desired, history = self.controller(
                    state, previous, history, torch.tensor([frame == 0]), goals[frame : frame + 1]
                )
            return desired.numpy()[0, scene_order]

        return target


def require_manipulation(report):
    """Require concrete pedal and deposit evidence for the measured-bin task."""
    press = [event for event in report["contact_point_checks"] if event["kind"] == "press"]
    checks = report["acceptance_checks"]
    checks["measured_pedal_load"] = bool(press) and all(event["passed"] for event in press)
    checks["measured_linkage_motion"] = bool(report["mechanism_results"]) and all(
        row["passed"] for row in report["mechanism_results"].values()
    )
    checks["measured_deposit"] = bool(report["goal_results"]) and all(
        row["passed"] for row in report["goal_results"].values()
    )
    checks["measured_detachment"] = bool(report["release_alignment"]) and all(
        row["measured_detachment_frame"] is not None for row in report["release_alignment"]
    )
    report["passed"] = all(checks.values())
    report["body_policy"] = {
        "name": "BONES-SEED 100k",
        "export_sha256": EXPORT_SHA256,
        "weights_sha256": WEIGHTS_SHA256,
    }
    return report
