"""Collision groups and contact region proposals on a rigid tabletop part."""

import numpy as np


def collision_ids(model, body):
    """Only active collision geometry on the contacted part."""
    ids = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
    if not len(ids):
        raise ValueError("Missing collision geometry on the grasped part")
    return ids


def surface_id(model, body):
    """Use the original mesh for support, surface normals and shape classification."""
    active = collision_ids(model, body)
    if len(active) == 1:
        return int(active[0])
    visual = np.flatnonzero(
        (model.geom_bodyid == body) & (model.geom_contype == 0) & (model.geom_dataid >= 0)
    )
    if len(visual) != 1:
        raise ValueError("A decomposed grasp needs one matching source surface")
    prefix = model.mesh(model.geom_dataid[visual[0]]).name + "_hull_"
    if any(not model.geom(i).name.startswith(prefix) for i in active):
        raise ValueError("Unrelated collision parts on the grasped body")
    return int(visual[0])


def pad_distances(model, data, pads, parts, limit):
    """Distance to the union, including collisions outside the intended patch."""
    import mujoco as mj

    if len(parts) == 1:
        return np.array([mj.mj_geomDistance(model, data, g, parts[0], limit, None) for g in pads])
    # Cull distant components with lower bounds from their bounding spheres.
    lower = (
        np.linalg.norm(data.geom_xpos[pads, None, :] - data.geom_xpos[parts][None, :, :], axis=2)
        - model.geom_rbound[pads, None]
        - model.geom_rbound[parts]
    )
    result = []
    for pad, row in zip(pads, lower, strict=True):
        gap = limit
        for idx in np.argsort(row):
            if row[idx] > max(gap, 0.0):
                break
            gap = min(gap, mj.mj_geomDistance(model, data, pad, parts[idx], limit, None))
        result.append(gap)
    return np.array(result)


def sample_pairs(vertices, faces, center, *, friction, anchor=None, limit=12):
    """Sample locally opposing patches in a level, world-oriented object frame.

    Search horizontal approach pairs on the source triangle surface. A candidate can
    cross a cavity. Always check the full collision union and physical replay.
    """
    from scipy.spatial import cKDTree

    triangles = vertices[faces]
    crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(crosses, axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        return []
    rng = np.random.default_rng(0)
    sample = rng.choice(len(areas), size=2500, p=areas / areas.sum())
    normals = crosses[sample] / areas[sample, None]
    weights = rng.dirichlet(np.ones(3), size=len(sample))
    points = np.einsum("ij,ijk->ik", weights, triangles[sample])
    ids = np.flatnonzero(
        (abs(normals[:, 2]) < 0.55) & (points[:, 2] > vertices[:, 2].min() + 0.003)
    )
    if not len(ids):
        return []
    origin = points[ids]
    probes = (
        origin[:, None, :] - normals[ids, None, :] * np.linspace(0.008, 0.092, 17)[None, :, None]
    )
    _, nearest = cKDTree(points).query(probes)
    i, j = np.unique(np.stack([np.repeat(ids, 17), nearest.ravel()]), axis=1)
    diff = points[j] - points[i]
    span = np.linalg.norm(diff, axis=1)
    axis = diff / np.maximum(1e-8, span[:, None])
    cosine = np.minimum(-(axis * normals[i]).sum(axis=1), (axis * normals[j]).sum(axis=1))
    usable = (
        (span >= 0.006)
        & (span <= 0.095)
        & (cosine >= 1 / np.sqrt(1 + friction**2))
        & (abs(axis[:, 2]) < 0.24)
    )
    mid = (points[i] + points[j]) * 0.5
    arm = mid - center
    eccentricity = np.linalg.norm(arm[:, :2], axis=1)
    cost = abs(span - 0.037) + 0.8 * eccentricity + 0.035 * (1 - cosine) + 0.4 * abs(arm[:, 2])
    if anchor is not None:
        cost += 0.85 * np.minimum(np.linalg.norm(mid - anchor, axis=1), 0.10)
    chosen = []
    for k in np.argsort(np.where(usable, cost, np.inf)):
        if not usable[k] or len(chosen) >= limit:
            break
        if any(
            np.linalg.norm(mid[k] - v["center"]) < 0.016 and abs(axis[k] @ v["axis"]) > 0.8
            for v in chosen
        ):
            continue
        chosen.append(
            {
                "center": mid[k],
                "axis": axis[k],
                "width": float(span[k]),
                "contacts": points[[i[k], j[k]]],
                "score": float(cost[k]),
            }
        )
    return chosen


def proposals(model, pose, geom, address, event, *, alternative=False):
    """Find region pairs on the stable support, before any hand IK."""
    import mujoco as mj

    from .contact_search import register

    initial, vertices = register(model, pose, geom, address, alternative=alternative)
    data = mj.MjData(model)
    data.qpos[:] = pose
    data.qpos[address : address + 7] = initial
    mj.mj_fwdPosition(model, data)
    body = model.geom_bodyid[geom]
    mesh = model.geom_dataid[geom]
    start = model.mesh_faceadr[mesh]
    faces = model.mesh_face[start : start + model.mesh_facenum[mesh]]
    com = data.xipos[body] - initial[:3]
    anchor = None
    if event.get("image_anchor_binding") == "measured_ray_intersection":
        anchor = data.xmat[body].reshape(3, 3) @ np.asarray(event["point_local_m"])
    friction = float(model.geom_friction[collision_ids(model, body), 0].min())
    pairs = sample_pairs(vertices, faces, com, friction=friction, anchor=anchor)
    return initial, vertices, pairs


def align_pair(initial, vertices, pair, reverse=False):
    """Yaw about gravity to put the two local contacts across the opposing pads."""
    from scipy.spatial.transform import Rotation

    axis = pair["axis"]
    turn = Rotation.from_euler("z", -np.arctan2(axis[1], axis[0]) + np.pi * reverse)
    pose = initial.copy()
    pose[3:] = (turn * Rotation.from_quat(initial[3:], scalar_first=True)).as_quat(
        scalar_first=True
    )
    return pose, turn.apply(vertices), turn.apply(pair["center"])
