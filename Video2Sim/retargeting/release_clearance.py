"""Replan wrist clearance and finger unloading from a failed tabletop replay."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def withdraw(model, target, times, lifts, physics, variant=0):
    """Clear the top of tall objects before approach and after opening."""
    import mujoco as mj

    from .mesh_grasp import _couple, _follow, _motors, _ramp

    side = lifts[0]["effector"].split("_")[0]
    palm = model.body(side + "_o6_hand_base_link").id
    motors = _motors(model, side)
    cols = model.jnt_qposadr[motors]
    first, last = lifts[0]["start_frame"], lifts[-1]["end_frame"] - 1
    table = physics["tabletop_return"]
    phase = np.minimum(times - times[first], times[last] - times)
    result = target.copy()
    d = mj.MjData(model)
    positions = []
    axes = []
    for row in target:
        d.qpos[:] = row
        mj.mj_kinematics(model, d)
        positions.append(d.xpos[palm].copy())
        axes.append(d.xmat[palm].reshape(3, 3).copy())
    pos = np.array(positions)
    tall = table["first_contact_frame"] == 0
    retained = table["detachment_frame"] is None
    before = _ramp(
        (times[first] - times - 0.035) / max(0.12, min(0.25, times[first] - times[0] - 0.04))
    )
    after = _ramp(
        (times - times[last] - 0.05) / max(0.14, min(0.25, times[-1] - times[last] - 0.05))
    )
    extra = [0.035, 0.061, 0.022, 0.046][variant]
    pos[:, 2] += extra * ((before if tall else 0) + (after if retained else 0))
    relief = [0.001, 0.003, -0.001, 0.004][variant]
    if physics["max_robot_penetration_m"] > 0.01 and not tall:
        relief += 0.002
    pos[:, 2] += relief
    for lift in lifts:
        end = times[lift["end_frame"] - 1]
        pos[:, 2] -= (
            [0.003, 0.004, 0.0, 0.006][variant]
            * _ramp((times - end + 0.19) / 0.14)
            * _ramp((end + 0.09 - times) / 0.11)
        )
    pos[:, 2] = gaussian_filter1d(pos[:, 2], 0.78)
    _follow(model, result, side, pos, np.array(axes))
    closed = np.median(target[first : last + 1, cols], axis=0)
    opened = np.maximum(closed - np.array([0.08, 0.22, 0.37, 0.37, 0.37, 0.37]), 0)
    opened[0] = closed[0] - [0.09, 0.22, 0.01, 0.35][variant]
    opened[1] = max(0, closed[1] - 0.22)
    lead = [0.0, 0.025, -0.015, 0.04][variant]
    alpha = _ramp(1 + (phase - lead) / 0.18)[:, None]
    values = opened + alpha * (closed - opened)
    values = gaussian_filter1d(values, 0.7, axis=0)
    _couple(model, result, motors, np.clip(values, *model.jnt_range[motors].T))
    return result
