"""Place grounded mechanisms from the unassisted G1 sweep and source event windows."""

import mujoco
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from ..retargeting.contacts import EFFECTORS


def _fit(regions, limit, previous=(0., 0.)):
    axes = np.vstack([r[0] for r in regions])
    centers = np.concatenate([r[0] @ r[1] for r in regions])
    half = np.concatenate([r[2] for r in regions])
    seed = np.mean([r[1] for r in regions], axis=0)
    previous = np.asarray(previous)
    solved = minimize(
        lambda xy: np.sum((xy - seed) ** 2),
        seed,
        method="SLSQP",
        constraints=[
            LinearConstraint(axes, centers - half, centers + half),
            {"type": "ineq", "fun": lambda xy: limit**2 - np.sum((xy + previous)**2)},
        ],
    )
    if not solved.success or np.any(np.abs(axes @ solved.x - centers) > half + 1e-6):
        return None
    return solved.x.tolist()


def from_replay(model, reference, times, robot_states, ticks, events, *, limit=0.22, previous=None):
    """Intersect allowable XY translations at downward tread crossings and hand opening."""
    data = mujoco.MjData(model)
    regions, evidence, blocked = {}, [], set()
    for event in events:
        release = event.get("goal_region")
        press = event.get("kind") == "press" and event["effector"].endswith("_foot")
        if not (press or release):
            continue
        part = event["target_body"] if press else release["destination_body"]
        root = model.body_rootid[part]
        name = model.body(root).name
        if not name.startswith("object_") or model.body_jntadr[root] >= 0:
            continue
        start = times[min(event["start_frame"], len(times) - 1)]
        end = times[min(event["end_frame"], len(times) - 1)]
        link = model.body(EFFECTORS[event["effector"]][0]).id
        frame = min(event["start_frame"] if press else event["end_frame"], len(times) - 1)
        data.qpos[:] = model.qpos0 if press else reference[frame]
        mujoco.mj_kinematics(model, data)
        row = {
            "object": name,
            "event": event.get("event_id"),
            "effector": event["effector"],
            "source_window_s": [float(start), float(end)],
            "source_binding": event.get("image_anchor_binding", event.get("source")),
            "kind": "press" if press else "release",
        }
        evidence.append(row)
        if press:
            boxes = np.flatnonzero(
                (model.geom_bodyid == part)
                & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
                & (model.geom_contype != 0)
            )
            pads = np.flatnonzero(
                (model.geom_bodyid == link)
                & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
                & (model.geom_contype != 0)
            )
            if not len(boxes) or not len(pads) or event.get("point_local_m") is None:
                row["status"] = "missing_tread_or_sole_geometry"
                blocked.add(name)
                continue
            anchor = data.xpos[part] + data.xmat[part].reshape(3, 3) @ event["point_local_m"]
            geom = min(boxes, key=lambda g: np.linalg.norm(data.geom_xpos[g] - anchor))
            rotation = data.geom_xmat[geom].reshape(3, 3).copy()
            center = data.geom_xpos[geom] + rotation[:, 2] * model.geom_size[geom, 2]
            half = model.geom_size[geom, :2] - 0.01
            if row["source_binding"] in (
                "measured_ray_intersection", "geometry_proximity_in_source_animation"
            ) and np.all(half > 0):
                # Intersect the observed anchor tolerance with the safe top face.
                local = (rotation.T @ (anchor - center))[:2]
                lo = np.maximum(-half, local - 0.025)
                hi = np.minimum(half, local + 0.025)
                center += rotation[:, :2] @ ((lo + hi) / 2)
                half = (hi - lo) / 2
            pads = pads[model.geom_pos[pads, 0] >= model.geom_pos[pads, 0].max() - 0.025]
            ix = np.flatnonzero((ticks >= start - 0.75) & (ticks <= end))
        else:
            rotation = data.xmat[part].reshape(3, 3).copy()
            low, high = np.array(release["lower_m"]), np.array(release["upper_m"])
            rim = (low + high) / 2
            rim[2] = high[2]
            center = data.xpos[part] + rotation @ rim
            opening = event.get("opening_frame")
            if opening is None:
                row["status"] = "unknown_release_window"
                blocked.add(name)
                continue
            ix = np.flatnonzero(
                (ticks >= times[min(opening, len(times) - 1)] - 0.12) & (ticks <= end + 0.12)
            )
        if rotation[2, 2] < 0.95 or len(ix) < 2:
            row["status"] = "unsupported_surface_or_window"
            blocked.add(name)
            continue
        row["target_world_m"] = center.tolist()
        points = []
        for i in ix:
            data.qpos[: robot_states.shape[1]] = robot_states[i]
            mujoco.mj_kinematics(model, data)
            if press:
                xyz = data.geom_xpos[pads].mean(0)
                xyz[2] -= model.geom_size[pads, 0].mean()
            else:
                xyz = (
                    data.xpos[link]
                    + data.xmat[link].reshape(3, 3) @ EFFECTORS[event["effector"]][1]
                )
            points.append(xyz)
        points = np.array(points)
        if press:
            # Grounded object height is fixed; solve the world-vertical top height
            # at the tread center for a translating object, keeping its source yaw.
            height = points[:, 2] - center[2]
            crosses = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
            approach = np.flatnonzero(ticks[ix] <= start)
            apex = approach[height[approach].argmax()] if len(approach) else height.argmax()
            row["approach_peak_above_surface_m"] = float(height[apex])
            row["approach_peak_time_s"] = float(ticks[ix[apex]])
            if not len(crosses):
                row.update(
                    status="no_descending_crossing", peak_above_surface_m=float(height.max()),
                    time_s=float(ticks[ix[np.argmax(height)]]),
                    point_world_m=points[np.argmax(height)].tolist(),
                )
                blocked.add(name)
                continue
            k = min(crosses, key=lambda k: abs(ticks[ix[k + 1]] - start))
            u = height[k] / (height[k] - height[k + 1])
            point = points[k] + u * (points[k + 1] - points[k])
            time = ticks[ix[k]] + u * (ticks[ix[k + 1]] - ticks[ix[k]])
        else:
            side = event["effector"].split("_")[0]
            addresses = [
                model.joint(f"{side}_o6_{digit}_mcp_pitch").qposadr[0]
                for digit in ("index", "middle", "ring", "pinky")
            ]
            flexion = robot_states[ix][:, addresses].mean(axis=1)
            k = int(np.argmax(-np.diff(flexion))) + 1
            if flexion[:k].max() - flexion[k:].min() < 0.05:
                row["status"] = "no_measured_opening_above_rim"
                blocked.add(name)
                continue
            point, time = points[k], ticks[ix[k]]
            if point[2] < center[2]:
                row.update(status="opening_below_rim", time_s=float(time), point_world_m=point.tolist())
                blocked.add(name)
                continue
            half = (high[:2] - low[:2]) / 2 - 0.01
        row.update(status="swept_region", time_s=float(time), point_world_m=point.tolist())
        row["within_source_window"] = bool(start <= time <= end)
        if np.any(half <= 0):
            blocked.add(name)
            row["status"] = "insufficient_surface_area"
            continue
        # Project the local footprint onto horizontal axes at fixed world height.
        axes = np.linalg.inv(rotation[:2, :2])
        row["footprint_axes"] = axes.tolist()
        row["footprint_half_m"] = half.tolist()
        regions.setdefault(name, []).append((axes, point[:2] - center[:2], half))
    shifts = {}
    for name, constraints in regions.items():
        if name not in blocked:
            xy = _fit(constraints, limit, (previous or {}).get(name, (0., 0.)))
            if xy is not None:
                shifts[name] = xy
            else:
                blocked.add(name)
    return shifts, {
        "method": "motor_replay_contact_regions",
        "events": evidence,
        "infeasible_objects": sorted(blocked),
        "translations_xy_m": shifts,
    }


def press_heights(model, states, times, events):
    """Measure approach clearance over the unloaded tread on the integrated timeline."""
    data = mujoco.MjData(model)
    rows = []
    for event in events:
        if event.get("kind") != "press" or event["effector"] not in ("left_foot", "right_foot"):
            continue
        body = model.body(EFFECTORS[event["effector"]][0]).id
        pads = np.flatnonzero(
            (model.geom_bodyid == body)
            & (model.geom_contype != 0)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        )
        part = event["target_body"]
        boxes = np.flatnonzero(
            (model.geom_bodyid == part)
            & (model.geom_contype != 0)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        )
        if not len(boxes) or not len(pads) or event.get("point_local_m") is None:
            continue
        data.qpos[:] = model.qpos0
        mujoco.mj_kinematics(model, data)
        target = data.xpos[part] + data.xmat[part].reshape(3, 3) @ event["point_local_m"]
        geom = min(boxes, key=lambda g: np.linalg.norm(data.geom_xpos[g] - target))
        top = float(data.geom_xpos[geom, 2] + model.geom_size[geom, 2] * data.geom_xmat[geom, 8])
        front = model.geom_pos[pads, 0] >= model.geom_pos[pads, 0].max() - 0.025
        begin = min(event["start_frame"], len(times) - 1)
        window = np.flatnonzero((times >= times[begin] - 0.75) & (times <= times[begin]))
        heights = []
        for i in window:
            data.qpos[:] = states[i]
            mujoco.mj_kinematics(model, data)
            z = data.geom_xpos[pads, 2] - model.geom_size[pads, 0]
            heights.append((z.min(), z[front].mean(), z[front].min()))
        sole, toe, lower_toe = np.array(heights).T
        rows.append(
            {
                "effector": event["effector"],
                "closed_surface_z_m": top,
                "peak_sole_z_m": float(sole.max()),
                "peak_mean_toe_z_m": float(toe.max()),
                "peak_lower_toe_z_m": float(lower_toe.max()),
                "peak_mean_toe_time_s": float(times[window[toe.argmax()]]),
                "cleared_before_press": bool(lower_toe.max() > top),
            }
        )
    return rows



def joint_contact_shift(measurement, previous, limit):
    """Fit one rigid translation and bounded limb corrections for incompatible regions."""
    shifts, corrections = {}, {}
    for name in measurement["infeasible_objects"]:
        events = [row for row in measurement["events"] if row["object"] == name]
        if not events or any("footprint_axes" not in row for row in events):
            continue
        prior = np.asarray(previous.get(name, (0.0, 0.0)))
        matrix = np.zeros((2 * len(events), 2 + 2 * len(events)))
        offsets, widths = [], []
        for i, row in enumerate(events):
            axis = np.asarray(row["footprint_axes"])
            span = slice(2 * i, 2 * i + 2)
            matrix[span, :2] = axis
            matrix[span, 2 * i + 2 : 2 * i + 4] = -axis
            difference = np.subtract(row["point_world_m"][:2], row["target_world_m"][:2])
            offsets.extend(axis @ difference)
            widths.extend(row["footprint_half_m"])
        offsets, widths = np.asarray(offsets), np.asarray(widths)
        fitted = minimize(
            lambda x: x[:2] @ x[:2] + 2.5 * (x[2:] @ x[2:]),
            np.zeros(matrix.shape[1]),
            method="SLSQP",
            bounds=[(-2 * limit, 2 * limit)] * 2 + [(-0.18, 0.18)] * (matrix.shape[1] - 2),
            constraints=[
                LinearConstraint(matrix, offsets - widths, offsets + widths),
                {"type": "ineq", "fun": lambda x, prior=prior: limit**2 - np.sum((prior + x[:2]) ** 2)},
            ],
            options={"ftol": 1e-9},
        )
        if not fitted.success:
            continue
        if np.any(np.abs(matrix @ fitted.x - offsets) > widths + 1e-6):
            continue
        shifts[name] = fitted.x[:2].tolist()
        for row, delta in zip(events, fitted.x[2:].reshape(-1, 2), strict=True):
            corrections[row["event"]] = delta.tolist()
    return shifts, corrections
