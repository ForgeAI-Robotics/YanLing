"""Prepend a variable-length approach while preserving the source interaction."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.retargeting.contacts import EFFECTORS


def smooth(t):
    return t**3 * (10 - 15 * t + 6 * t**2)


def approach(model, qpos, times, events, offset, *, yaw_deg=0.0, width_delta=0.0, swing_scale=1.0):
    """Move from an independently perturbed stance to the demonstrated start pose."""
    import mujoco

    from Video2Sim.retargeting.support import fit_support

    from .planning import plan, rotate

    data = mujoco.MjData(model)
    data.qpos[:] = qpos[0]
    mujoco.mj_forward(model, data)
    side_names = ("left_foot", "right_foot")
    feet = [model.body(EFFECTORS[side][0]).id for side in side_names]
    feet_pos = data.xpos[feet].copy()
    feet_rot = data.xmat[feet].reshape(2, 3, 3).copy()
    if abs(feet_pos[0, 2] - feet_pos[1, 2]) > 0.035:
        raise ValueError("An independent start requires a two-foot stance")
    plane = [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == 0 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
    ]
    if len(plane) != 1:
        raise ValueError("An independent start requires one horizontal floor")
    floor = data.geom_xpos[plane[0], 2]
    support_points = []
    for foot in feet:
        spheres = np.flatnonzero(
            (model.geom_bodyid == foot)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        if not len(spheres):
            raise ValueError("G1 foot model lacks sole contact spheres")
        points = data.geom_xpos[spheres].copy()
        points[:, 2] -= model.geom_size[spheres, 0]
        if abs(np.min(points[:, 2]) - floor) > 0.03:
            raise ValueError("An independent start requires both soles near the floor")
        points[:, 2] = floor
        support_points.append(points)
    pelvis_joint = model.body("pelvis").jntadr[0]
    root = int(model.jnt_qposadr[pelvis_joint])
    hand_objects = set()
    held_bodies = set()
    for event in events:
        if event["start_frame"] != 0 or event.get("kind", "grasp") not in ("grasp", "carry"):
            continue
        if not event["effector"].endswith("_hand") or not event["target_body"]:
            continue
        joint = model.body_jntadr[model.body_rootid[event["target_body"]]]
        if joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            hand_objects.add(int(model.jnt_qposadr[joint]))
            held_bodies.add(event["target_body"])

    dt = float(np.median(np.diff(times)))
    paths, phases, shifts, angles = plan(
        feet_pos,
        feet_rot,
        qpos[0, root : root + 7],
        offset,
        yaw_deg,
        width_delta,
        dt,
        swing_scale=swing_scale,
    )
    prefix = len(paths)
    frames = np.repeat(qpos[:1], prefix, axis=0)
    # Lower the pelvis only as needed for reach. Move held payloads rigidly with it.
    origin = qpos[0, root : root + 3]
    shift = np.column_stack([shifts, np.zeros(prefix)])
    ramp = smooth(
        np.clip((prefix - 1 - np.arange(prefix)) / max(3, round(0.22 * swing_scale / dt)), 0, 1)
    )
    shift[:, 2] = -max(0.0, origin[2] - floor - 0.759) * ramp
    for side, start, end in phases:
        u = np.linspace(0, 1, end - start + 1)
        shift[start : end + 1, :2] += (
            0.10
            * (paths[start : end + 1, 1 - side, :2] - paths[start : end + 1, side, :2])
            * np.sin(np.pi * u[:, None]) ** 2
        )
    turn = Rotation.from_rotvec(np.column_stack([np.zeros((prefix, 2)), angles]))
    for adr in [root, *sorted(hand_objects)]:
        frames[:, adr : adr + 3] = origin + shift + turn.apply(qpos[0, adr : adr + 3] - origin)
        base = Rotation.from_quat(np.roll(qpos[0, adr + 3 : adr + 7], -1))
        frames[:, adr + 3 : adr + 7] = np.roll((turn * base).as_quat(), 1, axis=1)
    for k, side in enumerate(("left", "right")):
        frames = fit_support(model, frames, side, paths[:, k])
    # Ease out the level-foot approximation before the original movement.
    legs = [
        model.joint(f"{side}_{joint}_joint").qposadr[0]
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    frames[:, legs] = qpos[0, legs] + ramp[:, None] * (frames[:, legs] - qpos[0, legs])
    from .balance import correct_approach, match_entry

    initial_holds = [e for e in events if e["target_body"] in held_bodies and e["start_frame"] == 0]
    holds = [{**e, "end_frame": prefix, "opening_frame": prefix} for e in initial_holds]
    frames = correct_approach(
        model, frames, paths, phases, dt, root, hand_objects, holds, ramp, legs, qpos[0]
    )
    match_entry(model, frames, qpos, dt, hand_objects)
    if np.max(abs(np.diff(frames[:, legs], axis=0))) / dt > 9:
        raise ValueError("Discontinuous approach")
    contacts = copy.deepcopy(events)
    for event in contacts:
        extends_grasp = (
            event["start_frame"] == 0
            and event["effector"].endswith("_hand")
            and event.get("kind", "grasp") in ("grasp", "carry")
            and event["target_body"] in held_bodies
        )
        for key in ("start_frame", "end_frame", "opening_frame"):
            if key in event and (key != "start_frame" or not extends_grasp):
                event[key] += prefix
    for k, side in enumerate(side_names):
        swings = [(a, b) for foot, a, b in phases if foot == k]
        for start, end in zip(
            [0] + [b for a, b in swings], [a for a, b in swings] + [prefix], strict=True
        ):
            target = support_points[k].copy()
            yaw = np.deg2rad(paths[start, k, 3]) - np.arctan2(feet_rot[k, 1, 0], feet_rot[k, 0, 0])
            for point in target:
                point[:2] = paths[start, k, :2] + rotate(point[:2] - feet_pos[k, :2], yaw)
            if end > start:
                contacts.append(
                    {
                        "effector": side,
                        "target_body": 0,
                        "kind": "support",
                        "start_frame": start,
                        "end_frame": end,
                        "point_local_m": target.mean(axis=0).tolist(),
                        "sole_points_m": target.tolist(),
                        "source": "stance_approach_foot_ik",
                    }
                )
    extended_times = np.r_[np.arange(prefix) * dt + times[0], times + prefix * dt]
    return np.concatenate((frames, qpos)), extended_times, contacts, prefix
