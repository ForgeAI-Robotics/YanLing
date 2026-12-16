"""Encode SMPL-X observations in the 24-joint SONIC human command frame."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

Y_UP_TO_Z_UP = Rotation.from_euler("x", 90, degrees=True)
SMPL_BASE = Rotation.from_quat([0.5, 0.5, 0.5, 0.5])
JOINTS = np.r_[np.arange(22), 39, 54]


def resample(values, frames):
    return interp1d(np.arange(len(values)), values, axis=0)(frames)


def quat(rot):
    return rot.as_quat()[..., [3, 0, 1, 2]]


def wrist_commands(poses):
    commands = np.empty((len(poses), 6))
    for hand, elbow, wrist in ((0, 17, 19), (1, 18, 20)):
        elbow_rot = Rotation.from_rotvec(poses[:, elbow])
        twist = elbow_rot.as_quat()
        twist[:, [0, 2]] = 0
        swing = Rotation.from_quat(twist).inv() * elbow_rot
        elbow_angles = swing.as_euler("XYZ")
        angles = Rotation.from_rotvec(poses[:, wrist]).as_euler("XYZ")
        commands[:, hand] = (1 - 2 * hand) * (elbow_angles[:, 0] + angles[:, 0])
        commands[:, 2 + hand] = angles[:, 1]
        commands[:, 4 + hand] = elbow_angles[:, 2] + angles[:, 2]
    return commands


def human_commands(motion, smplx, times):
    frames = np.interp(times, motion["time_s"], np.arange(len(motion["time_s"])))
    poses = motion["body_axis_angle"].reshape(-1, 21, 3)
    basis = Y_UP_TO_Z_UP if str(motion["up_axis"]) == "y" else Rotation.identity()
    world_root = basis * Rotation.from_rotvec(motion["root_axis_angle"])
    orientation = world_root * SMPL_BASE.inv()
    with np.load(smplx, allow_pickle=True, encoding="latin1") as template:
        rest = template["J_regressor"] @ template["v_template"]
        parents = template["kintree_table"][0].astype(int)[: len(rest)]
    world = np.empty((len(poses), len(rest), 3))
    world[:, 0] = rest[0]
    posed_rotations = [world_root]
    identity = Rotation.identity(len(poses))
    for joint in range(1, len(rest)):
        parent = parents[joint]
        world[:, joint] = world[:, parent] + posed_rotations[parent].apply(
            rest[joint] - rest[parent]
        )
        limb = Rotation.from_rotvec(poses[:, joint - 1]) if joint <= 21 else identity
        posed_rotations.append(posed_rotations[parent] * limb)
    local = np.einsum("tji,tkj->tki", orientation.as_matrix(), world[:, JOINTS])
    return {
        "joints": resample(local, frames),
        "orientation": quat(Slerp(np.arange(len(poses)), orientation)(frames)),
        "wrists": resample(wrist_commands(poses), frames),
    }
