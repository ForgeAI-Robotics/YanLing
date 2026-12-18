"""Bounded wrist and closure corrections driven by the observed contact trace."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def correction(model, target, times, lifts, physics, *, variant=0):
    """Adjust robot targets only. Each result still needs a fresh physical replay."""
    import mujoco as mj

    from .mesh_grasp import _couple, _follow, _motors, _ramp

    if variant not in (0, 1, 2):
        raise ValueError("Unknown grip correction")
    side = lifts[0]["effector"].split("_")[0]
    palm = model.body(side + "_o6_hand_base_link").id
    motors = _motors(model, side)
    cols = model.jnt_qposadr[motors]
    report = physics["tabletop_return"]
    first = lifts[0]["start_frame"]
    last = lifts[-1]["end_frame"] - 1
    phase = np.minimum(times - times[first], times[last] - times)
    q = target.copy()
    data = mj.MjData(model)
    points = []
    rotations = []
    for row in q:
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        points.append(data.xpos[palm].copy())
        rotations.append(data.xmat[palm].reshape(3, 3).copy())
    pos = np.array(points)
    closed = np.median(q[first : last + 1, cols], axis=0)
    lost = min(lift["opposed_fraction"] for lift in report["lifts"]) < 0.90
    # Keep the approach above the support and avoid lifting during unloading.
    if report["first_contact_frame"] == 0:
        pos[:, 2] += 0.047 * _ramp((times[first] - times - 0.03) / 0.24)
    pressure = (0.047, 0.085, 0.026)[variant] if lost else (0.0, -0.008, 0.009)[variant]
    if physics["max_robot_penetration_m"] > 0.01:
        pressure = min(pressure, -0.026)
    retreat = (0.004, 0.001, 0.006)[variant]
    for event in lifts:
        begin = event["start_frame"]
        end = event["end_frame"] - 1
        wave = pos[begin : end + 1, 2]
        axis = np.linspace(0, 1, len(wave))
        trend = wave[0] + (wave[-1] - wave[0]) * axis
        span = (wave - trend).max()
        if span > 0.046:
            wave[:] = trend + (wave - trend) * (0.046 / span)
        pos[:, 2] -= (
            retreat
            * _ramp((times - times[end] + 0.18) / 0.15)
            * _ramp((times[end] + 0.12 - times) / 0.14)
        )
    pos[:, 2] = gaussian_filter1d(pos[:, 2], 0.72)
    _follow(model, q, side, pos, np.asarray(rotations))
    open_delta = np.array([0.02, 0.15, 0.23, 0.23, 0.23, 0.23])
    if variant == 1:
        open_delta *= 1.35
    flex = closed + np.array([0, 0.65, 1, 1, 0.75, 0.55]) * pressure
    # Stop squeezing just before unloading. Opening must lead upward withdrawal.
    weight = _ramp(1 + (phase - 0.014) / 0.18)[:, None]
    values = closed - open_delta + weight * (flex - closed + open_delta)
    values = gaussian_filter1d(values, 0.7, axis=0)
    _couple(model, q, motors, np.clip(values, *model.jnt_range[motors].T))
    return q
