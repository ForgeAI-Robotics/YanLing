"""Short two-foot adjustment within an existing 50 Hz pre-contact interval."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.retargeting.support import fit_support, swing_path


def _ease(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def approach_pair(
    model,
    command,
    layout,
    *,
    heading_deg,
    scale=1.0,
    turn=0.42,
    height=0.048,
    drop=0.033,
    stance_offset=(0.0, 0.0),
):
    """Move toward the transformed stance via IK. Only propose lower-body commands.

    For an initially stationary pickup. The caller must keep the measured start,
    object intent, reference, hand events and original acceptance gates unchanged.
    """
    if (
        command.ndim != 2
        or command.shape[1] != 65
        or len(command) < 73
        or model.nq != 65
        or not np.isfinite([heading_deg, scale, turn, height, drop]).all()
        or not 0 <= scale <= 1.6
        or not 0 <= turn <= 1.2
        or not 0.01 <= height <= 0.09
        or not 0 <= drop <= 0.06
    ):
        raise ValueError("Invalid stationary approach")
    u = command.copy()
    d = mj.MjData(model)
    d.qpos[:] = u[0]
    mj.mj_kinematics(model, d)
    loc = command[0, :3]
    center = command[0, 58:61]
    theta = layout.yaw_deg * turn
    r = Rotation.from_euler("z", theta, degrees=True)
    offset = np.asarray(stance_offset, float)
    if offset.shape != (2,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.35:
        raise ValueError("Invalid stance correction")
    goal_center = center + np.r_[offset, 0.0] - r.apply(center - loc - [layout.x_m, layout.y_m, 0])
    delta = (goal_center - loc) * scale
    delta *= min(1.0, 0.31 / max(1e-12, np.linalg.norm(delta)))
    angle = np.deg2rad(heading_deg + 90)
    left_first = delta @ np.array([np.cos(angle), np.sin(angle), 0]) > 0
    n = 72
    t = np.arange(len(u))
    alpha = _ease((t - 4) / 56)
    u[:, :3] = loc + delta * alpha[:, None]
    u[:, 2] -= drop * _ease(t / 12) * _ease((71 - t) / 13)
    u[:, [4, 5, 6, 3]] = (
        Rotation.from_euler("z", alpha * theta, degrees=True)
        * Rotation.from_quat(command[0, [4, 5, 6, 3]])
    ).as_quat()
    for side in ("left", "right"):
        b = model.body(side + "_ankle_roll_link").id
        mat = d.xmat[b].reshape(3, 3)
        ankle = d.xpos[b]
        yaw = np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))
        goal = r.apply(ankle - loc) + loc + delta
        start = 9 if left_first == (side == "left") else 34
        target = swing_path(
            n, np.r_[ankle, yaw], [(start, start + 22, np.r_[goal, yaw + theta], height)]
        )
        tilt = Rotation.from_euler("z", -yaw, degrees=True).as_matrix() @ mat
        u[:n] = fit_support(model, u[:n], side, target, tilt=np.tile(tilt, (n, 1, 1)))
    u[0] = command[0]
    return u
