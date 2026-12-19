"""Bounded decomposition for free rigid meshes with inertial properties kept intact."""

import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

OPTIONS = {
    "threshold": 0.035,
    "max_convex_hull": 24,
    "resolution": 1200,
    "mcts_nodes": 10,
    "mcts_iterations": 48,
    "mcts_max_depth": 3,
    "preprocess_resolution": 60,
    "seed": 0,
    "decimate": True,
    "max_ch_vertex": 96,
}


def collision_parts(mesh, cache):
    """Partition in asset coordinates. Keep near-convex objects on their original hull."""

    mesh = mesh.copy()
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Invalid solid mesh")
    mesh.merge_vertices()
    if min(mesh.extents) <= 0 or np.linalg.matrix_rank(mesh.vertices - mesh.centroid) < 3:
        raise ValueError("Invalid solid mesh")
    if abs(mesh.volume) >= 0.92 * mesh.convex_hull.volume and mesh.is_watertight:
        return [], "near_convex"
    from importlib.metadata import version

    import coacd

    key = hashlib.sha256(json.dumps([version("coacd"), OPTIONS], sort_keys=True).encode())
    key.update(np.asarray(mesh.vertices, dtype="<f8").tobytes())
    key.update(np.asarray(mesh.faces, dtype="<i4").tobytes())
    path = Path(cache) / (key.hexdigest() + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return [z[k] for k in z.files], key.hexdigest()
    source = coacd.Mesh(
        np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)
    )
    raw = coacd.run_coacd(source, **OPTIONS)
    if not raw or len(raw) > OPTIONS["max_convex_hull"]:
        raise ValueError("Invalid convex decomposition")
    if len(raw) == 1:
        return [], "single_hull"
    # Remeshing and decimation can displace the original support plane.
    # Recover hulls from the actual source triangles using the proposed regions.
    points = mesh.triangles_center
    distances = []
    for vertices, _ in raw:
        planes = ConvexHull(vertices).equations
        distances.append(
            np.concatenate(
                [
                    np.max(block @ planes[:, :3].T + planes[:, 3], axis=1)
                    for block in np.array_split(points, max(1, len(points) // 2048))
                ]
            )
        )
    labels = np.argmin(distances, axis=0)
    parts = []
    slivers = []
    for i in np.unique(labels):
        v = mesh.vertices[np.unique(mesh.faces[labels == i])]
        if len(v) < 4 or np.linalg.matrix_rank(v - v.mean(0)) < 3:
            slivers.append(v)
            continue
        hull = ConvexHull(v)
        parts.append(v[hull.vertices])
    if len(parts) < 2:
        return [], "single_hull"
    for sliver in slivers:
        _merge(parts, sliver)
    if not np.allclose(mesh.extents, np.ptp(np.vstack(parts), axis=0), atol=1e-7):
        raise ValueError("Decomposition lost part of the surface")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        np.savez_compressed(staged, *parts)
        os.replace(staged, path)
    return parts, key.hexdigest()


def _merge(parts, sliver):
    j = int(np.argmin([np.linalg.norm(v - sliver.mean(axis=0), axis=1).min() for v in parts]))
    combined = np.vstack((parts[j], sliver))
    parts[j] = combined[ConvexHull(combined).vertices]


def attach_parts(root, body, geom, parts, scale):
    """Keep visual mass on the original mesh and add invisible, massless collision hulls."""
    if not parts:
        return 0
    parts = list(parts)
    # Near-planar slivers cannot be compiled as solid meshes by MuJoCo.
    # Merge their vertices, retaining the original surface and support plane.
    while len(parts) > 1:
        small = next(
            (i for i, v in enumerate(parts) if ConvexHull(v).volume * scale**3 < 1e-10), None
        )
        if small is None:
            break
        sliver = parts.pop(small)
        _merge(parts, sliver)
    if len(parts) == 1:
        return 0
    template = dict(geom.attrib)
    geom.set("contype", "0")
    geom.set("conaffinity", "0")
    asset = root.find("asset")
    for i, vertices in enumerate(parts):
        name = f"{template['mesh']}_hull_{i}"
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=" ".join(f"{x:.10g}" for x in (vertices * scale).ravel()),
        )
        attrs = dict(template, name=name, mesh=name, mass="0", rgba="0 0 0 0", group="3")
        attrs.pop("density", None)
        ET.SubElement(body, "geom", attrs)
    return len(parts)
