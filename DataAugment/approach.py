"""Shared approach fitting and physical screening for both publication modes."""

import mujoco as mj
import numpy as np

from Video2Sim.retargeting.reference_fit import limit_acceleration
from Video2Sim.retargeting.temporal import motion_metrics

from .balance import screen
from .setup import approach


def check_join(reference, augmented, times, clock, n, *, model=None):
    if n < 2 or not np.array_equal(augmented[n:], reference):
        raise ValueError("Interaction samples changed")
    if not np.allclose(clock[n:] - clock[n], times - times[0], atol=1e-9, rtol=0):
        raise ValueError("Interaction clock changed")
    if model is not None:
        before, after = np.empty((2, model.nv))
        mj.mj_differentiatePos(
            model, before, clock[n] - clock[n - 1], augmented[n - 1], reference[0]
        )
        mj.mj_differentiatePos(model, after, times[1] - times[0], reference[0], reference[1])
        if np.max(np.abs(before - after)) > 1.0:
            raise ValueError("Approach velocity mismatch")
    elif np.max(np.abs(augmented[n - 1] - reference[0])) > 1e-7:
        raise ValueError("Approach endpoint mismatch")


def smooth_steps(model, q, n, dt):
    legs = np.array(
        [
            model.joint(f"{side}_{part}_joint").id
            for side in ("left", "right")
            for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
    )
    addr = model.jnt_qposadr[legs]
    x = q[:n, addr]
    low = np.maximum(x - 0.012, model.jnt_range[legs, 0])
    high = np.minimum(x + 0.012, model.jnt_range[legs, 1])
    for bound in (low, high):
        bound[[0, 1, -2, -1]] = x[[0, 1, -2, -1]]
    q[:n, addr] = limit_acceleration(x, 34.8 * dt**2, low, high)


def check_steps(model, q, clock, n, contacts):
    data = mj.MjData(model)
    feet = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    hinges = np.flatnonzero(model.jnt_limited & (model.jnt_type == mj.mjtJoint.mjJNT_HINGE))
    angles = q[:, model.jnt_qposadr[hinges]]
    bounds = model.jnt_range[hinges]
    if (
        not np.isfinite(q).all()
        or np.any(angles < bounds[:, 0] - 1e-7)
        or np.any(angles > bounds[:, 1] + 1e-7)
    ):
        raise ValueError("Nonfinite pose or joint limit violation")
    soles = [
        np.flatnonzero(
            (model.geom_bodyid == foot)
            & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        for foot in feet
    ]
    xy = [np.empty((n, len(ids), 2)) for ids in soles]
    depth = 0.0
    for i, pose in enumerate(q[:n]):
        data.qpos[:] = pose
        mj.mj_fwdPosition(model, data)
        for positions, ids in zip(xy, soles, strict=True):
            positions[i] = data.geom_xpos[ids, :2]
        depth = max(depth, max((-c.dist for c in data.contact), default=0.0))
    drift = []
    for event in contacts:
        if event.get("source") != "stance_approach_foot_ik":
            continue
        foot = int(event["effector"] == "right_foot")
        stance = xy[foot][event["start_frame"] : event["end_frame"]]
        drift.append(float(np.max(np.linalg.norm(stance - stance[0], axis=-1))))
    quality = motion_metrics(model, q, clock)
    if (
        quality["body_max_acceleration_rad_s2"] > 35
        or quality.get("hand_max_acceleration_rad_s2", 0) > 60
    ):
        raise ValueError("Acceleration exceeded")
    if depth > 0.010 or len(drift) < 3 or max(drift) > 0.005:
        raise ValueError(f"Collision or stance drift {depth:.5f} / {max(drift, default=0):.5f}")
    return {
        "approach_peak_overlap_m": float(depth),
        "support_sole_drift_m": max(drift),
        "motion": quality,
        "steps": len(drift) - 2,
        "interaction_identical": True,
    }


def fit(model, reference, times, contacts, proposal):
    dt = float(np.median(np.diff(times)))
    if dt <= 0 or not np.allclose(np.diff(times), dt):
        raise ValueError("Expected uniform frame timing")
    failures = []
    for scale in (1.3, 1.5, 1.7):
        try:
            q, t, events, n = approach(
                model,
                reference,
                times,
                contacts,
                proposal["setup_offset_m"],
                yaw_deg=proposal["turn_deg"],
                width_delta=proposal["width_delta_m"],
                swing_scale=scale,
            )
            smooth_steps(model, q, n, dt)
            check_join(reference, q, times, t, n, model=model)
            checks = check_steps(model, q, t, n, events)
            checks["balance"] = screen(model, q, t, events, n)
            return q, t, events, n, dict(**checks, swing_scale=scale, retries=failures)
        except ValueError as error:
            failures.append(str(error))
    raise ValueError(" | ".join(failures))
