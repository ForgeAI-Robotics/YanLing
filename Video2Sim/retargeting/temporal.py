"""Whole-trajectory regularization in robot coordinates; object tracks stay fixed."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def smooth_columns(values, times, acceleration_weight=0.00015):
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return values.copy()
    dt = float(np.median(np.diff(times)))
    if dt <= 0 or not np.allclose(np.diff(times), dt, rtol=1e-3, atol=1e-6):
        raise ValueError("Temporal regularization requires a uniform positive clock")
    n = len(values)
    second = (
        sparse.diags(
            [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)
        )
        / dt**2
    )
    weights = np.ones(n)
    weights[[0, -1]] = 20
    matrix = sparse.diags(weights) + acceleration_weight * (second.T @ second)
    return np.asarray(spsolve(matrix.tocsc(), weights[:, None] * values)).reshape(values.shape)


def smooth_robot(model, qpos, times, robot_nq, acceleration_weight=0.00015):
    import mujoco

    q = qpos.copy()
    scalar = [
        j
        for j in range(model.njnt)
        if model.jnt_qposadr[j] < robot_nq
        and model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    ]
    addr = model.jnt_qposadr[scalar]
    values = smooth_columns(q[:, addr], times, acceleration_weight)
    for k, j in enumerate(scalar):
        if model.jnt_limited[j]:
            values[:, k] = np.clip(values[:, k], *model.jnt_range[j])
    q[:, addr] = values
    q[:, :3] = smooth_columns(q[:, :3], times, acceleration_weight)
    quaternion = q[:, 3:7].copy()
    for i in range(1, len(quaternion)):
        if np.dot(quaternion[i - 1], quaternion[i]) < 0:
            quaternion[i] *= -1
    quaternion = smooth_columns(quaternion, times, acceleration_weight)
    q[:, 3:7] = quaternion / np.maximum(np.linalg.norm(quaternion, axis=1, keepdims=True), 1e-12)
    # Reapply mechanical coupling, never independently filter dependent joints.
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
            a, b = model.eq_obj1id[i], model.eq_obj2id[i]
            if b >= 0 and model.jnt_qposadr[a] < robot_nq and model.jnt_qposadr[b] < robot_nq:
                q[:, model.jnt_qposadr[a]] = np.polynomial.polynomial.polyval(
                    q[:, model.jnt_qposadr[b]], model.eq_data[i, :5]
                )
    return q


def motion_metrics(model, qpos, times):
    import mujoco

    result = {}
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    dt = np.diff(times)
    for label, is_hand in [("body", False), ("hand", True)]:
        joints = [
            j
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            and (
                model.body_rootid[model.jnt_bodyid[j]] == pelvis
                if pelvis >= 0
                else not model.joint(j).name.startswith("object_")
            )
            and ("_o6_" in model.joint(j).name) == is_hand
        ]
        if not joints or len(qpos) < 3:
            continue
        velocity = np.diff(qpos[:, model.jnt_qposadr[joints]], axis=0) / dt[:, None]
        acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1])[:, None] / 2)
        result[label + "_max_speed_rad_s"] = float(np.max(abs(velocity)))
        result[label + "_max_acceleration_rad_s2"] = float(np.max(abs(acceleration)))
        result[label + "_rms_acceleration_rad_s2"] = float(np.sqrt(np.mean(acceleration**2)))
    return result
