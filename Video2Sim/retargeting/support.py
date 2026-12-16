"""Calibrate a G1 reference against observed swing windows and world ankle poses."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def swing_path(count, initial, steps):
    """Interpolate (x, y, z, yaw degrees) with stationary intervals between steps."""
    path = np.tile(np.asarray(initial, float), (count, 1))
    if path.shape != (count, 4) or count < 1:
        raise ValueError("Expected an initial ankle pose")
    ticks = np.arange(count)
    previous = 0
    for start, end, goal, lift in steps:
        if not previous <= start < end < count or lift < 0:
            raise ValueError("Invalid swing interval or clearance")
        u = np.clip((ticks - start) / (end - start), 0, 1)
        change = np.asarray(goal, float) - path[-1]
        change[3] = (change[3] + 180) % 360 - 180
        path += (u * u * (3 - 2 * u))[:, None] * change
        path[:, 2] += lift * np.sin(np.pi * u) ** 2
        previous = end
    if not np.isfinite(path).all():
        raise ValueError("Non-finite step")
    return path


def smooth_upper(model, q, hz):
    """Filter upper-body angles before contact repair, preserving other bodies."""
    if hz <= 0:
        raise ValueError("Expected positive frame rate")
    result = q.copy()
    for i, col in enumerate(model.jnt_qposadr):
        name = model.joint(i).name
        if not name.startswith(("left_", "right_", "waist_")):
            continue
        if any(key in name for key in ("shoulder_", "elbow_", "waist_", "wrist_", "_o6_")):
            result[:, col] = gaussian_filter1d(q[:, col], 1.55 * hz / 30, mode="nearest")
            if "wrist_" in name or "_o6_" in name:
                result[:, col] = gaussian_filter1d(result[:, col], 1.75 * hz / 30, mode="nearest")
    return result


def fit_support(model, q, side, target, tolerance_m=0.003, *, tilt=None):
    """Fit a six-axis leg only. Reject unreachable poses before returning the clip."""
    import mujoco as mj

    target = np.asarray(target, float)
    if (
        side not in ("left", "right")
        or target.shape != (len(q), 4)
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected side and one finite ankle target per frame")
    a = mj.MjData(model)
    j = np.zeros((6, model.nv))
    body = model.body(side + "_ankle_roll_link").id
    joints = [
        model.joint(side + "_" + name + "_joint").id
        for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    cols = model.jnt_dofadr[joints]
    addr = model.jnt_qposadr[joints]
    bounds = model.jnt_range[joints].T
    result = q.copy()
    for i, (x, y, z, yaw) in enumerate(target):
        a.qpos[:] = q[i]
        if i:
            a.qpos[addr] = result[i - 1, addr]
        goal = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        if tilt is not None:
            goal = goal @ tilt[i]
        for iteration in range(25):
            mj.mj_kinematics(model, a)
            mj.mj_comPos(model, a)
            rotation = Rotation.from_matrix(goal @ a.xmat[body].reshape(3, 3).T).as_rotvec()
            error = np.r_[[x, y, z] - a.xpos[body], 0.16 * rotation]
            if np.linalg.norm(error) < 1e-6 or iteration == 24:
                break
            mj.mj_jacBody(model, a, j[:3], j[3:], body)
            jac = j[:, cols].copy()
            jac[3:] *= 0.16
            step = np.linalg.solve(jac.T @ jac + 0.00012 * np.eye(6), jac.T @ error)
            a.qpos[addr] = np.clip(a.qpos[addr] + np.clip(step, -0.16, 0.16), *bounds)
        if np.linalg.norm(error[:3]) > tolerance_m or np.linalg.norm(rotation) > np.deg2rad(3):
            raise ValueError(f"Unreachable {side} ankle at frame {i}")
        result[i, addr] = a.qpos[addr]
    return result
