"""Audit transient bottle/body and non-adjacent arm/body collisions."""

import numpy as np
from scipy.spatial import ConvexHull


def convex_contact(vertices, center, orientation, planes, lower, upper):
    local = (vertices - center) @ orientation
    ids = np.flatnonzero(((local >= lower) & (local <= upper)).all(axis=1))
    if not len(ids):
        return 0.0, None
    distances = (local[ids] @ planes[:, :3].T + planes[:, 3]).max(axis=1)
    index = int(distances.argmin())
    return max(0.0, -float(distances[index])), int(ids[index])


def segment_hits(starts, ends, triangles):
    """Count finite segments intersecting a non-adjacent triangle surface."""
    lo = triangles.min(axis=1)
    hi = triangles.max(axis=1)
    first = triangles[:, 0]
    e1 = triangles[:, 1] - first
    e2 = triangles[:, 2] - first
    hits = 0
    for a, b in zip(np.array_split(starts, max(1, (len(starts) + 95) // 96)),
                    np.array_split(ends, max(1, (len(ends) + 95) // 96)), strict=True):
        keep = (np.minimum(a, b)[:, None] <= hi) & (np.maximum(a, b)[:, None] >= lo)
        rows, cols = np.nonzero(keep.all(axis=-1))
        ray = b[rows] - a[rows]
        cross = np.cross(ray, e2[cols])
        det = np.sum(e1[cols] * cross, axis=-1)
        valid = np.abs(det) > 1e-12
        rows, cols, ray, cross, det = (v[valid] for v in (rows, cols, ray, cross, det))
        rel = a[rows] - first[cols]
        u = np.sum(rel * cross, axis=-1) / det
        cross2 = np.cross(rel, e1[cols])
        v = np.sum(ray * cross2, axis=-1) / det
        t = np.sum(e2[cols] * cross2, axis=-1) / det
        hits += int(((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-5) & (t < 1 - 1e-5)).sum())
    return hits


def patch_hits(vertices, faces_a, faces_b):
    if not len(faces_a) or not len(faces_b):
        return 0
    a, b = vertices[faces_a], vertices[faces_b]
    lo = np.maximum(a.min(axis=(0, 1)), b.min(axis=(0, 1)))
    hi = np.minimum(a.max(axis=(0, 1)), b.max(axis=(0, 1)))
    if np.any(lo > hi):
        return 0
    a = a[((a.min(axis=1) <= hi) & (a.max(axis=1) >= lo)).all(axis=1)]
    b = b[((b.min(axis=1) <= hi) & (b.max(axis=1) >= lo)).all(axis=1)]
    if not len(a) or not len(b):
        return 0
    return (segment_hits(a.reshape(-1, 3), np.roll(a, -1, axis=1).reshape(-1, 3), b)
            + segment_hits(b.reshape(-1, 3), np.roll(b, -1, axis=1).reshape(-1, 3), a))


def outward_separation(obstacles, moving, direction):
    forward = np.array([-direction[1], direction[0], 0.0])
    side = obstacles @ forward
    swept = moving @ forward
    pad = 0.006
    near = ((side >= swept.min() - pad) & (side <= swept.max() + pad)
            & (obstacles[:, 2] >= moving[:, 2].min() - pad)
            & (obstacles[:, 2] <= moving[:, 2].max() + pad))
    if not near.any():
        return 0.0
    return max(0.0, float((obstacles[near] @ direction).max() - (moving @ direction).min() + pad))


def audit_body_collisions(human, joints, faces, labels, hand, mesh, centers, orientations, opening):
    hull = ConvexHull(mesh).equations
    lower, upper = mesh.min(axis=0), mesh.max(axis=0)
    non_hand = np.setdiff1d(np.arange(human.shape[1]), hand)
    right_arm = np.isin(labels, [17, 19, 21, *range(40, 55)])
    forearm = np.isin(labels, [19, 21, *range(40, 55)])
    body = np.isin(labels, range(14))
    moving_faces = faces[forearm[faces].all(axis=1)]
    body_faces = faces[body[faces].all(axis=1)]
    direction = (joints[:, 2] - joints[:, 1]).mean(axis=0)
    direction[2] = 0.0
    direction /= np.linalg.norm(direction)
    worst = {"depth_m": 0.0}
    bottle_frames, arm_frames = [], []
    separation = 0.0
    for frame, skin in enumerate(human):
        depth, index = convex_contact(skin[non_hand], centers[frame], orientations[frame], hull, lower, upper)
        if depth > worst["depth_m"]:
            vertex = non_hand[index]
            worst = {"depth_m": depth, "frame": frame, "human_vertex": int(vertex),
                     "smplx_joint": int(labels[vertex])}
        if depth > 0.001:
            bottle_frames.append(frame)
            if frame < opening and not right_arm[non_hand[index]]:
                prop = mesh @ orientations[frame].T + centers[frame]
                separation = max(separation, outward_separation(skin[~right_arm], prop, direction))
        intersections = patch_hits(skin, moving_faces, body_faces)
        if intersections:
            arm_frames.append(frame)
            if frame < opening:
                separation = max(separation, outward_separation(skin[body], skin[forearm], direction))
    return {"worst_bottle_non_grasp_body_contact": worst, "bottle_body_collision_frames": bottle_frames,
            "right_forearm_or_hand_self_collision_frames": arm_frames,
            "carry_repair_offset_world_m": (direction * separation).tolist()}
