"""Align each object hierarchy to reachable G1 contacts without moving its anchors."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..retargeting.contacts import EFFECTORS, effector_point
from .build import numbers


def human_headings(joints):
    right = joints[:, 2, :2] - joints[:, 1, :2]
    return np.arctan2(right[:, 0], -right[:, 1])


def robot_headings(qpos):
    forward = Rotation.from_quat(qpos[..., [4, 5, 6, 3]]).apply([1, 0, 0])
    return np.arctan2(forward[..., 1], forward[..., 0])


def source_layout(model, events, human_xy, human_heading, qpos):
    yaw = robot_headings(qpos) - human_heading
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    rotate = Rotation.from_rotvec([0, 0, yaw])
    layout = {}
    for event in events:
        body = model.body(model.body_rootid[event["target_body"]])
        if not body.name.startswith("object_"):
            continue
        j = body.jntadr[0]
        if j >= 0 and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        relative = body.pos[:2] - human_xy
        distance = np.linalg.norm(relative)
        if distance < 0.03:
            continue
        ray = rotate.apply(np.r_[relative / distance, 0])[:2]
        layout[body.name] = {
            "yaw_delta_rad": yaw,
            "bearing_xy": ray.tolist(),
            "registration_xy_m": (qpos[:2] + distance * ray - body.pos[:2]).tolist(),
            "source_position_xy_m": body.pos[:2].tolist(),
            "source_heading_rad": float(
                Rotation.from_quat(body.quat[[1, 2, 3, 0]]).as_euler("xyz")[2]
            ),
        }
    return layout


def heading_error(qpos, human_heading, events):
    heading = robot_headings(qpos)
    error = heading - heading[0] - (human_heading[: len(heading)] - human_heading[0])
    keys = [
        min(len(heading) - 1, k)
        for event in events
        if event["target_body"]
        for k in (event["start_frame"], event["end_frame"] - 1)
    ]
    return float(
        np.degrees(np.max(np.abs(np.arctan2(np.sin(error[keys]), np.cos(error[keys]))), initial=0))
    )


def propose(model, trajectory, events, checks, previous, *, limit=0.22, layout=None, times=None):
    data = mujoco.MjData(model)
    measured = {check["event_id"]: check for check in checks}
    groups = {}
    evidence = []
    sole = {}
    for side in ("left_foot", "right_foot"):
        foot = model.body(EFFECTORS[side][0]).id
        pads = np.flatnonzero(
            (model.geom_bodyid == foot)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        if len(pads):
            front = model.geom_pos[pads, 0]
            sole[foot] = pads[front >= front.max() - 0.025]
    for event in events:
        part = event["target_body"]
        local = event.get("point_local_m")
        name = model.body(model.body_rootid[part]).name
        if local is None or not name.startswith("object_"):
            continue
        start = event["start_frame"]
        end = min(event.get("opening_frame", event["end_frame"]), len(trajectory))
        if event["kind"] in ("grasp", "carry"):
            end = min(end, start + 5)
        if end <= start:
            continue
        errors = []
        soles = []
        frames = np.unique(np.linspace(start, end - 1, min(end - start, 31), dtype=int))
        for frame in frames:
            data.qpos[:] = trajectory[frame]
            mujoco.mj_kinematics(model, data)
            anchor = data.xpos[part] + data.xmat[part].reshape(3, 3) @ local
            _, reachable = effector_point(model, data, event, sole)
            errors.append(reachable - anchor)
            soles.append(reachable.copy())
        errors = np.asarray(errors)
        passed = measured.get(event.get("event_id"), {}).get("passed", False)
        heights = abs(errors[:, 2])
        delta = (
            np.zeros(2)
            if passed
            else np.average(errors[:, :2], axis=0, weights=1 / (0.025 + heights))
        )
        landing = None
        projected = False
        if event["kind"] == "press" and event["effector"].endswith("_foot"):
            seeds = np.flatnonzero((errors[:, 2] >= -0.025) & (errors[:, 2] <= 0.035))
            if len(seeds):
                index = seeds[
                    np.argmin(heights[seeds] + 0.025 * (frames[seeds] - start) / (end - start))
                ]
                landing = int(frames[index])
                if not passed:
                    delta = errors[index, :2]
            elif not passed:
                delta = np.zeros(2)
                # A loaded interval can begin after touchdown. Look for an actual
                # descending sole during approach, then verify the new distance in physics.
                if times is not None and start > 1:
                    first = int(np.searchsorted(times, times[start] - 0.55))
                    prior = None
                    for frame in range(first, start):
                        data.qpos[:] = trajectory[frame]
                        mujoco.mj_kinematics(model, data)
                        anchor = data.xpos[part] + data.xmat[part].reshape(3, 3) @ local
                        _, point = effector_point(model, data, event, sole)
                        error = point - anchor
                        if prior is not None and prior[2] >= 0 and error[2] < 0:
                            blend = prior[2] / (prior[2] - error[2])
                            delta = (prior + blend * (error - prior))[:2]
                            landing = frame
                        prior = error
                if landing is None and times is not None:
                    data.qpos[:] = trajectory[0]
                    mujoco.mj_kinematics(model, data)
                    _, initial = effector_point(model, data, event, sole)
                    positions = np.asarray(soles)
                    center = np.median(positions[:, :2], axis=0)
                    settled = np.linalg.norm(positions[:, :2] - center, axis=1) <= 0.025
                    if settled.mean() >= 0.5 and np.linalg.norm(center - initial[:2]) >= 0.04:
                        # Place the tread at the executed step in XY even if the swing
                        # was too low. Only the next torque replay can verify load.
                        delta = np.median(errors[settled, :2], axis=0)
                        projected = True
        groups.setdefault(name, []).append((delta, 5.0 if passed else 1.0, passed))
        evidence.append(
            {
                "projected_landing_xy": projected,
                "event_id": event.get("event_id"),
                "object": name,
                "reachable_xy_error_m": delta.tolist(),
                "closest_height_error_m": float(heights.min()),
                "had_loaded_contact": passed,
                "reachable_contact_frame": landing,
            }
        )
    targets = dict(previous)
    for name, group in groups.items():
        if all(passed for _, _, passed in group):
            continue
        delta = np.average([d for d, _, _ in group], axis=0, weights=[w for _, w, _ in group])
        if (
            layout
            and name in layout
            and not any(
                event["kind"] == "press"
                and event["effector"].endswith("_foot")
                and model.body(model.body_rootid[event["target_body"]]).name == name
                for event in events
            )
        ):
            ray = np.asarray(layout[name]["bearing_xy"])
            delta = ray * np.dot(delta, ray)
        offset = np.asarray(previous.get(name, (0, 0))) + delta
        if np.linalg.norm(offset) >= 0.003:
            targets[name] = (offset * min(1.0, limit / max(np.linalg.norm(offset), 1e-9))).tolist()
    return targets, evidence


def relocate(scene, model, qpos, translations, *, layout=None):
    """Move object roots together with free-joint source tracks, before contact refinement."""
    layout = layout or {}
    if not translations and not layout:
        return model, qpos
    tree = ET.parse(scene)
    world = tree.getroot().find("worldbody")
    for name in translations.keys() | layout.keys():
        shift = np.asarray(translations.get(name, (0.0, 0.0)))
        body = model.body(name)
        node = world.find(f"body[@name='{name}']")
        pos = body.pos.copy()
        if name in layout:
            registered = layout[name]
            shift = shift + registered["registration_xy_m"]
            orientation = Rotation.from_rotvec(
                [0, 0, registered["yaw_delta_rad"]]
            ) * Rotation.from_quat(body.quat[[1, 2, 3, 0]])
            node.set("quat", numbers(orientation.as_quat()[[3, 0, 1, 2]]))
        pos[:2] += shift
        node.set("pos", numbers(pos))
        joint = body.jntadr[0]
        if joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            start = model.jnt_qposadr[joint]
            qpos[:, start : start + 2] += shift
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    return mujoco.MjModel.from_xml_path(str(scene)), qpos
