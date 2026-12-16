"""Quasi-static support geometry for the native pedal-deposit planner."""

import numpy as np
from scipy.spatial import ConvexHull, Delaunay


def support_planes(
    left_sole, right_sole, toe_offsets, right_in_contact, *, pedal_tops=None, on_pedal=None
):
    """Outward unit normals and offsets of each planned support polygon."""
    polygons = []
    for frame, (offset, contact) in enumerate(zip(toe_offsets, right_in_contact, strict=True)):
        points = left_sole[:, :2]
        if contact:
            right = right_sole[:, :2] + offset[:2]
            if on_pedal is not None and on_pedal[frame]:
                # A shoe can overhang the pedal. Count only sole samples above it.
                inside = Delaunay(pedal_tops[frame, :, :2]).find_simplex(right) >= 0
                right = right[inside]
            points = np.concatenate((points, right))
        polygons.append(ConvexHull(points).equations)
    planes = np.zeros((len(polygons), max(map(len, polygons)), 3), dtype=np.float32)
    for frame, polygon in enumerate(polygons):
        planes[frame, : len(polygon)] = polygon
    return planes


def mass_center_proxy(joints):
    """Bilateral segment midpoint approximation, for kinematics only."""
    segments = (
        (0, 12, 0.497),
        (12, 15, 0.081),
        (1, 4, 0.10),
        (2, 5, 0.10),
        (4, 7, 0.0465),
        (5, 8, 0.0465),
        (7, 10, 0.0145),
        (8, 11, 0.0145),
        (16, 18, 0.028),
        (17, 19, 0.028),
        (18, 20, 0.016),
        (19, 21, 0.016),
        (20, 20, 0.006),
        (21, 21, 0.006),
    )
    return sum((joints[:, a] + joints[:, b]) * (0.5 * weight) for a, b, weight in segments)
