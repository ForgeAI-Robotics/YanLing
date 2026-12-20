"""Motor preflight proposals for standing G1 interactions. No object or goal writes."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .temporal import smooth_robot


def _g1(model, poses):
    root = model.body("pelvis").id
    robot_joints = np.flatnonzero(model.body_rootid[model.jnt_bodyid] == root)
    if (
        poses.ndim != 2
        or poses.shape[1] != model.nq
        or len(poses) < 3
        or not np.isfinite(poses).all()
        or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        or not np.array_equal(robot_joints, np.arange(52))
        or not np.array_equal(model.jnt_qposadr[1:52], np.arange(7, 58))
    ):
        raise ValueError("Expected a floating G1 with 51 body and O6 coordinates")


def standing_prior(
    model, poses, times, *, waist_center=0.14, waist_scale=0.4, knee_floor=0.53, clearance=0.12
):
    """Trade extreme hip and waist pitch for paired flexion while keeping the reach."""
    _g1(model, poses)
    if not (
        0 <= knee_floor <= 0.8
        and 0 <= waist_scale <= 1
        and -0.28 <= waist_center <= 0.34
        and 0 <= clearance <= 0.25
    ):
        raise ValueError("Invalid standing prior")
    q = smooth_robot(model, poses, times, 58, 0.0001)
    pitch = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")
    delta = (pitch[:, 1] + 0.04) * 0.8
    pitch[:, 1] -= delta
    q[:, 3:7] = Rotation.from_euler("ZYX", pitch).as_quat()[:, [3, 0, 1, 2]]
    waist = model.joint("waist_pitch_joint").qposadr[0]
    pitch0 = q[:, waist].copy()
    q[:, waist] = np.clip((pitch0 + delta - waist_center) * waist_scale + waist_center, -0.28, 0.34)
    knees = []
    for side, sign in [("left", 1), ("right", -1)]:
        hip, knee, ankle, roll, shoulder = [
            model.joint(f"{side}_{joint}_joint").qposadr[0]
            for joint in ("hip_pitch", "knee", "ankle_pitch", "shoulder_roll", "shoulder_pitch")
        ]
        knees.append(knee)
        bend = np.maximum(0, knee_floor - q[:, knee])
        q[:, knee] += bend
        q[:, hip] += delta
        q[:, hip] -= 0.5 * bend
        q[:, ankle] -= 0.5 * bend
        q[:, roll] += sign * clearance * np.clip((0.7 + q[:, shoulder]) / 0.6, 0, 1)
        q[:, shoulder] += pitch0 + delta - q[:, waist]
    q[:, 2] -= 0.62 * (np.cos(poses[:, knees] * 0.5) - np.cos(q[:, knees] * 0.5)).mean(1)
    return smooth_robot(model, q, times, 58, 0.00012)


def fit_reach(model, poses, side, points, weight, *, offset=(0, 0, 0.071), direction=None):
    """Fit only the active arm, with penalties on distance to the source and prior correction."""
    _g1(model, poses)
    points, weight, offset = map(np.asarray, (points, weight, offset))
    if (
        side not in ("left", "right")
        or points.shape != (len(poses), 3)
        or weight.shape != (len(poses),)
        or offset.shape != (3,)
        or not all(np.isfinite(x).all() for x in (points, weight, offset))
        or weight.min() < 0
        or weight.max() > 1
    ):
        raise ValueError("Invalid world-space hand path")
    if direction is not None:
        direction = np.asarray(direction)
        if direction.shape != points.shape or not np.allclose(
            np.linalg.norm(direction, axis=1), 1, atol=1e-3
        ):
            raise ValueError("Expected a unit direction at every frame")
    arm = [
        model.joint(f"{side}_{name}_joint")
        for name in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
    ids = np.array([j.qposadr[0] for j in arm])
    dof = np.array([j.dofadr[0] for j in arm])
    lo, hi = np.array([j.range for j in arm]).T
    hand = model.body(side + "_o6_hand_base_link").id
    d = mj.MjData(model)
    jac = np.empty((3, model.nv))
    angular = np.empty_like(jac)
    q = poses.copy()
    prior = np.zeros(7)
    for k in np.flatnonzero(weight > 1.0e-7):
        if k == 0 or weight[k - 1] <= 1.0e-7:
            prior.fill(0)
        d.qpos[:] = q[k]
        seed = q[k, ids]
        mj.mj_kinematics(model, d)
        frame = d.xmat[hand].reshape(3, 3)
        point = d.xpos[hand] + frame @ offset
        goal = point + weight[k] * (points[k] - point)
        axis = frame[:, 2].copy()
        d.qpos[ids] = np.clip(seed + prior, lo, hi)
        for _ in range(13):
            mj.mj_kinematics(model, d)
            mj.mj_comPos(model, d)
            frame = d.xmat[hand].reshape(3, 3)
            point = d.xpos[hand] + frame @ offset
            mj.mj_jac(model, d, jac, angular, point, hand)
            matrix = jac[:, dof]
            error = goal - point
            if direction is not None:
                matrix = np.vstack([matrix, 0.083 * np.cross(angular[:, dof].T, frame[:, 2]).T])
                error = np.r_[
                    error, 0.083 * (axis + weight[k] * (direction[k] - axis) - frame[:, 2])
                ]
            bias = 0.00022 * (seed - d.qpos[ids]) + 0.00025 * (seed + prior - d.qpos[ids])
            change = np.linalg.solve(
                matrix.T @ matrix + 0.00095 * np.eye(7), matrix.T @ error + bias
            )
            d.qpos[ids] = np.clip(
                d.qpos[ids] + np.clip(change, -0.14, 0.14), lo + 0.005, hi - 0.005
            )
            if np.max(np.abs(change)) < 0.0003:
                break
        q[k, ids] = d.qpos[ids]
        prior = q[k, ids] - seed
    return q


def measured_proposal(model, reference, integrated, times, *, weight=0.0001):
    """Build a new candidate from integrated robot states. Validate it in a fresh rollout."""
    _g1(model, reference)
    if (
        integrated.shape != reference.shape
        or not np.isfinite(integrated).all()
        or not np.allclose(integrated[0], reference[0], atol=1e-10, rtol=0)
        or not np.isfinite(weight)
        or weight < 0
    ):
        raise ValueError("Expected matching start states and a complete physical trial")
    q = reference.copy()
    q[:, :58] = integrated[:, :58]
    for _ in range(2):
        q = smooth_robot(model, q, times, 58, weight)
    phase = np.clip((times - times[0]) / 0.24, 0, 1)
    q[:, :58] += (1 - phase**2 * (3 - 2 * phase))[:, None] * (reference[0, :58] - q[0, :58])
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[0] = reference[0]
    return q
