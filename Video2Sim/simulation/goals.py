"""Explicit asset-derived goal regions; never infer task success from a filename."""

import numpy as np


def box_container(model, body_name):
    """Recognize the five axis-aligned box walls of a declared container.

    Unsupported meshes/articulated containers return None, not a guessed region.
    """
    import mujoco

    lower = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, body_name + "_opening_lower")
    upper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, body_name + "_opening_upper")
    if lower >= 0 and upper >= 0 and model.site_bodyid[lower] == model.site_bodyid[upper]:
        return {"destination_body": int(model.site_bodyid[lower]),
                "lower_m": model.site_pos[lower].tolist(), "upper_m": model.site_pos[upper].tolist(),
                "method": "asset_defined_opening"}

    try:
        body = model.body(body_name).id
        ids = {
            key: model.geom(body_name + "_" + key).id
            for key in ("bottom", "left", "right", "front", "back")
        }
    except KeyError:
        try:
            root = model.body(body_name).id
        except KeyError:
            return None
        # Visual assets use indexed primitives on a fixed container part.
        for body in np.flatnonzero(model.body_rootid == root):
            geometries = np.flatnonzero(
                (model.geom_bodyid == body) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
            )
            if len(geometries) != 5 or model.body_jntnum[body]:
                continue
            p, s = model.geom_pos[geometries], model.geom_size[geometries]
            base = int(np.argmin(p[:, 2]))
            if s[base, 2] >= min(s[base, :2]):
                continue
            walls = [i for i in range(5) if i != base]
            ids = {"bottom": geometries[base]}
            for axis, low, high in ((0, "left", "right"), (1, "front", "back")):
                aligned = sorted(
                    (i for i in walls if s[i, axis] < s[i, 1 - axis]), key=lambda i: p[i, axis]
                )
                if (
                    len(aligned) != 2
                    or not p[aligned[0], axis] < p[base, axis] < p[aligned[1], axis]
                ):
                    break
                ids.update({low: geometries[aligned[0]], high: geometries[aligned[1]]})
            if len(ids) == 5:
                break
        else:
            return None
    if any(
        model.geom_bodyid[g] != body
        or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX
        or not np.allclose(abs(model.geom_quat[g]), [1, 0, 0, 0])
        for g in ids.values()
    ):
        return None
    p, s = model.geom_pos, model.geom_size
    lo = [
        p[ids["left"], 0] + s[ids["left"], 0],
        p[ids["front"], 1] + s[ids["front"], 1],
        p[ids["bottom"], 2] + s[ids["bottom"], 2],
    ]
    hi = [
        p[ids["right"], 0] - s[ids["right"], 0],
        p[ids["back"], 1] - s[ids["back"], 1],
        min(p[g, 2] + s[g, 2] for k, g in ids.items() if k != "bottom"),
    ]
    if np.any(np.asarray(hi) <= lo):
        return None
    return {
        "destination_body": int(body),
        "lower_m": lo,
        "upper_m": hi,
        "method": "explicit_destination_five_box_walls",
    }


def collision_bounds(model, data, object_body, region, gravity=None):
    """Bounds in the destination frame, optionally projected down to its opening."""
    import mujoco

    destination = region["destination_body"]
    rotation = data.xmat[destination].reshape(3, 3)
    origin = data.xpos[destination]
    basis = rotation.copy()
    offset = np.zeros(3)
    if gravity is not None:
        local_gravity = gravity @ rotation
        if local_gravity[2] >= -1e-6:
            return None
        slope = local_gravity[:2] / local_gravity[2]
        basis[:, :2] -= rotation[:, 2, None] * slope
        offset[:2] = slope * region["upper_m"][2]

    points = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != object_body or not model.geom_contype[g]:
            continue
        kind = model.geom_type[g]
        attitude = data.geom_xmat[g].reshape(3, 3)
        center = (data.geom_xpos[g] - origin) @ basis + offset
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start : start + count]
            points.extend(local @ (attitude.T @ basis) + center)
        else:
            size = model.geom_size[g]
            coordinates = attitude.T @ basis
            lengths = np.linalg.norm(coordinates, axis=0)
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(coordinates).T @ size
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = size[0] * lengths
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                extent = np.linalg.norm(size[:, None] * coordinates, axis=0)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                extent = size[0] * np.linalg.norm(coordinates[:2], axis=0) + size[1] * abs(
                    coordinates[2]
                )
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = size[0] * lengths + size[1] * abs(coordinates[2])
            else:
                return None
            points.extend((center - extent, center + extent))
    if not points:
        return None
    points = np.asarray(points)
    return points.min(0), points.max(0)


def alignment_correction(lo, hi, region, clearance_m):
    """Smallest destination-frame shift bringing the footprint above the opening."""
    lower, upper = np.asarray(region["lower_m"]), np.asarray(region["upper_m"])
    start, stop = lower[:2] + clearance_m - lo[:2], upper[:2] - clearance_m - hi[:2]
    if np.any(start > stop):
        return None
    return np.r_[np.clip(np.zeros(2), start, stop), max(0.0, upper[2] + clearance_m - lo[2])]


def release_alignment(model, data, object_body, region, tolerance_m=0.002, *, velocity=None):
    bounds = collision_bounds(model, data, object_body, region, gravity=model.opt.gravity)
    if bounds is None:
        return {"passed": False, "reason": "invalid_gravity_projection"}
    lo, hi = bounds
    direct_shift = alignment_correction(lo, hi, region, -tolerance_m)
    flight_shift = np.zeros(3)
    flight_time = 0.0
    if velocity is not None:
        rotation = data.xmat[region["destination_body"]].reshape(3, 3)
        speed = velocity @ rotation
        gravity = model.opt.gravity @ rotation
        height = max(0.0, lo[2] - region["upper_m"][2])
        fall = -gravity[2]
        flight_time = (speed[2] + np.sqrt(speed[2] ** 2 + 2 * fall * height)) / fall
        flight_shift[:2] = flight_time * (speed[:2] - speed[2] * gravity[:2] / gravity[2])
    landing = alignment_correction(lo + flight_shift, hi + flight_shift, region, -tolerance_m)
    correction = alignment_correction(lo + flight_shift, hi + flight_shift, region, 0.006)
    center = 0.5 * (lo[:2] + hi[:2])
    opening_center = (np.asarray(region["lower_m"]) + region["upper_m"])[:2] * 0.5
    return {
        "passed": bool(
            direct_shift is not None
            and np.linalg.norm(direct_shift) <= 1e-6
            and landing is not None
            and np.linalg.norm(landing) <= 1e-6
        ),
        "gravity_projection_passed": bool(
            direct_shift is not None and np.linalg.norm(direct_shift) <= 1e-6
        ),
        "flight_time_to_rim_s": float(flight_time),
        "flight_shift_at_rim_m": flight_shift[:2].tolist(),
        "footprint_offset_from_opening_center_m": (center - opening_center).tolist(),
        "projected_lower_m": lo[:2].tolist(),
        "projected_upper_m": hi[:2].tolist(),
        "height_above_rim_m": float(lo[2] - region["upper_m"][2]),
        "required_translation_m": None if correction is None else correction.tolist(),
    }


def release_feedback(report):
    """Return a bounded correction only when contact persisted to a measured release."""
    alignment = report["release_alignment"]
    if (report["held_contact_fraction"] or 0.0) < 0.9 or len(alignment) != 1:
        return None
    event = alignment[0]
    shift = event["measured"].get("required_translation_m")
    if event["measured_detachment_frame"] is None or shift is None:
        return None
    delta = np.asarray(shift, dtype=float)
    distance = np.linalg.norm(delta)
    if not 0.002 < distance <= 0.10:
        return None
    return (delta * min(1.0, 0.045 / distance)).tolist()


def containment(model, data, object_body, region, tolerance_m=0.002):
    """Check the entire collision geometry, allowing only a small contact tolerance."""
    bounds = collision_bounds(model, data, object_body, region)
    if bounds is None:
        return {"passed": False, "reason": "unsupported_object_collision_geometry"}
    lo, hi = bounds
    return {
        "passed": bool(
            np.all(lo >= np.asarray(region["lower_m"]) - tolerance_m)
            and np.all(hi <= np.asarray(region["upper_m"]) + tolerance_m)
        ),
        "object_lower_m": lo.tolist(),
        "object_upper_m": hi.tolist(),
        "region": region,
        "tolerance_m": tolerance_m,
    }
