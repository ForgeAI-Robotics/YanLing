"""Compare measured G1 leg motion with the planned stance on a level floor."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .g1 import JOINT_NAMES

LEG_NAMES = tuple(name for name in JOINT_NAMES if any(s in name for s in ("hip", "knee", "ankle")))


def oscillation_deg(model, poses, times):
    """High-frequency RMS for ranking comparable trials, not a fall detector."""
    t = np.asarray(times)
    if len(t) < 16 or np.max(np.diff(t)) >= 0.125:
        return None
    clock = np.linspace(t[0], t[-1], len(t))
    joints = [model.joint(n).qposadr[0] for n in LEG_NAMES]
    legs = np.stack([np.interp(clock, t, np.asarray(poses)[:, j]) for j in joints], axis=1)
    sos = butter(4, 4.0, btype="highpass", fs=1 / (clock[1] - clock[0]), output="sos")
    return float(np.degrees(np.sqrt(np.mean(sosfiltfilt(sos, legs, axis=0) ** 2))))


def unsupported_intervals(times, planned, measured, excluded):
    """A flat planned sole and an entirely elevated measured sole must coincide."""
    mask = (np.max(np.abs(planned), axis=1) <= 0.005) & (measured.min(axis=1) > 0.010)
    edges = np.flatnonzero(np.diff(np.r_[0, mask & ~excluded, 0])).reshape(-1, 2)
    return [
        {
            "start_s": float(times[a]),
            "end_s": float(times[b - 1]),
            "duration_s": float(times[b - 1] - times[a]),
            "max_clearance_m": float(measured[a:b].min(axis=1).max()),
        }
        for a, b in edges
        if times[b - 1] - times[a] >= 0.10 - 1e-8
    ]


def leg_quality(model, reference, actual, times, events):
    """Audit physical states without changing replay, targets or source timing."""
    import mujoco as mj

    result = {
        "reference_highpass_rms_deg": oscillation_deg(model, reference, times),
        "executed_highpass_rms_deg": oscillation_deg(model, actual, times),
        "unplanned_lift": {},
    }
    floors = np.flatnonzero(
        (model.geom_type == mj.mjtGeom.mjGEOM_PLANE)
        & (model.geom_bodyid == 0)
        & (np.abs(model.geom_quat[:, 0]) > 0.999999)
        & (model.geom_contype != 0)
    )
    if len(floors) != 1:
        return result
    floor_z = model.geom_pos[floors[0], 2]
    data = mj.MjData(model)
    for side in ("left", "right"):
        body = model.body(side + "_ankle_roll_link").id
        pads = np.flatnonzero(
            (model.geom_bodyid == body)
            & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & (model.geom_contype != 0)
        )
        if len(pads) < 3:
            continue

        def heights(poses, link=body, ids=pads):
            z = np.empty((len(poses), len(ids)))
            for i, pose in enumerate(poses):
                data.qpos[:] = pose
                mj.mj_kinematics(model, data)
                z[i] = (
                    data.xpos[link, 2]
                    + model.geom_pos[ids] @ data.xmat[link, 6:9]
                    - model.geom_size[ids, 0]
                    - floor_z
                )
            return z

        excluded = np.zeros(len(times), bool)
        for event in events:
            if event["effector"] == side + "_foot" and event["target_body"] != 0:
                excluded[event["start_frame"] : event["end_frame"]] = True
        result["unplanned_lift"][side] = unsupported_intervals(
            times, heights(reference), heights(actual), excluded
        )
    periods = [v for side in result["unplanned_lift"].values() for v in side]
    if len(result["unplanned_lift"]) == 2:
        result["longest_unplanned_lift_s"] = max((v["duration_s"] for v in periods), default=0.0)
        result["stance_preserved"] = result["longest_unplanned_lift_s"] < 0.60 - 1e-8
    return result
