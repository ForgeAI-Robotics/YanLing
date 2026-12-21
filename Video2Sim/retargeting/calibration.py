"""Event-driven G1 calibration, applied before reference diagnostics."""

import numpy as np

from .support import fit_support, smooth_upper
from .surface_repair import repair_arm


def _weight(size, hz):
    ramp = max(1, round(hz * 0.10))
    index = np.arange(size)
    phase = np.minimum(index, size - 1 - index) / ramp
    return np.sin(0.5 * np.pi * np.clip(phase, 0, 1)) ** 2


def _stance(model, q, side, active, hz):
    """Lock a near-level, observed ground stance. Never flatten a swing or pedal."""
    import mujoco as mj

    foot = model.body(side + "_ankle_roll_link").id
    pads = np.flatnonzero(
        (model.geom_bodyid == foot)
        & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
        & (model.geom_contype != 0)
    )
    if not len(pads):
        return q, "missing_sole_geometry"
    height = float(np.max(model.geom_size[pads, 0] - model.geom_pos[pads, 2]))
    data = mj.MjData(model)
    samples = []
    for pose in q:
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        r = data.xmat[foot].reshape(3, 3)
        samples.append([*data.xpos[foot], np.arctan2(r[1, 0], r[0, 0]), r[2, 2]])
    samples = np.asarray(samples)
    if np.min(samples[:, 4]) < np.cos(np.deg2rad(9)) or np.max(abs(samples[:, 2] - height)) > 0.018:
        return q, "nonlevel_or_swing"
    center = np.median(samples[:, :2], axis=0)
    yaw = np.unwrap(samples[:, 3])
    if (
        np.ptp(yaw) > np.deg2rad(12)
        or np.linalg.norm(samples[:, :2] - center, axis=1).max() > 0.055
    ):
        return q, "ambiguous_step"
    target = np.tile([*center, height, np.degrees(np.median(yaw))], (len(q), 1))
    try:
        candidate = fit_support(model, q, side, target)
    except ValueError:
        return q, "unreachable"
    if np.max(abs(candidate - q)) > 0.22:
        return q, "large_correction"
    return q + active[:, None] * (candidate - q), "adjusted"


def _nearby_surfaces(model, pose, body, point, geoms):
    """Use the recorded object-local contact to exclude remote parts of a rigid body."""
    if point is None or len(geoms) < 2:
        return geoms
    import mujoco as mj

    from .contacts import surface_point

    data = mj.MjData(model)
    data.qpos[:] = pose
    mj.mj_fwdPosition(model, data)
    world = data.xpos[body] + data.xmat[body].reshape(3, 3) @ np.asarray(point)
    distances = []
    for g in geoms:
        hit = surface_point(model, data, g, world)
        distances.append(hit[1] if hit is not None else np.inf)
    return geoms[np.asarray(distances) <= min(distances) + 0.015]


def calibrate(model, q, times, events, *, protected=None):
    """Blend local corrections around contact windows, with attraction only during contact."""
    result = q.copy()
    log = []
    if len(times) < 3:
        return result, log
    hz = 1.0 / float(np.median(np.diff(times)))
    for event in events:
        effector = event["effector"]
        if effector not in ("left_hand", "right_hand", "left_foot", "right_foot"):
            continue
        if event["confidence"] < 0.7 or event.get("status") == "uncertain" or effector == protected:
            continue
        side, limb = effector.split("_")
        body = int(event["target_body"])
        start, end = max(0, event["start_frame"]), min(len(q), event["end_frame"])
        if limb == "hand" and event.get("opening_frame") is not None:
            end = min(end, int(event["opening_frame"]))
        if end - start < max(5, round(0.20 * hz)):
            continue
        record = {"effector": effector, "start_frame": int(start), "end_frame": int(end)}
        window = result[start:end]
        blend = _weight(len(window), hz)
        if limb == "foot" and body == 0:
            candidate, record["status"] = _stance(model, window, side, blend, hz)
        elif limb == "hand" and body > 0 and event.get("kind") != "release":
            geoms = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
            if not len(geoms):
                log.append(dict(record, status="missing_collision_geometry"))
                continue
            geoms = _nearby_surfaces(model, window[0], body, event.get("point_local_m"), geoms)
            # Allow the approach to resolve collisions before the contact boundary.
            # Only attract inside the detected interval. Do not force closure after release.
            padding = max(1, round(0.15 * hz))
            first, last = max(0, start - padding), min(len(q), end + padding)
            ticks = np.arange(first, last)
            active = (ticks >= start) & (ticks < end)
            blend = np.ones(len(ticks))
            if first < start:
                blend[: start - first] = np.linspace(0, 1, start - first, endpoint=False)
            if last > end:
                blend[end - first :] = np.linspace(1, 0, last - end + 1)[1:]
            start, end = first, last
            window = result[start:end]
            candidate, diagnostics = repair_arm(
                model,
                window,
                side,
                model.body(body).name,
                geoms,
                active,
                hz,
                adapt_digits=True,
                blend=blend,
            )
            record.update(
                status="adjusted" if diagnostics["selected"] else "unchanged",
                repair=diagnostics,
                grip_geoms=[int(g) for g in geoms],
            )
        else:
            continue
        result[start:end] = candidate
        log.append(record)
    return result, log


def contact_tracks(calibration, count):
    """Retain the same collision surfaces through smoothing, excluding approach and release."""
    ticks = np.arange(count)
    tracks = []
    for entry in calibration:
        if not entry.get("grip_geoms"):
            continue
        tracks.append({
            "side": entry["effector"].split("_")[0],
            "grip_geoms": entry["grip_geoms"],
            "active": (ticks >= entry["start_frame"]) & (ticks < entry["end_frame"]),
        })
    return tracks


def prepare_motion(model, q, times, protected=None):
    """Denoise before IK, keeping a separately fitted hand and its release intact."""
    if len(times) < 3:
        return q.copy()
    filtered = smooth_upper(model, q, 1.0 / np.median(np.diff(times)))
    if protected:
        prefix = protected.split("_")[0] + "_o6_"
        for j, col in enumerate(model.jnt_qposadr):
            if model.joint(j).name.startswith(prefix):
                filtered[:, col] = q[:, col]
    return filtered
