"""Replace single primitives with local metric meshes, independent of motion evidence."""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .specification import identifier


def bind_meshes(root, bindings, output, scale):
    """Use only trusted run configuration, never paths from a vision model."""
    import trimesh

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    folder = Path(output) / "assets"
    folder.mkdir(exist_ok=True)
    records = []
    for binding in bindings:
        obj, part = (identifier(binding[k]) for k in ("object", "part"))
        name = f"object_{obj}_{part}"
        body = root.find(f".//body[@name='{name}']")
        if body is None or len(body.findall("geom")) != 1:
            raise ValueError(f"Expected one geometry on {name}")
        geom = body.find("geom")
        if geom.get("type") not in ("box", "cylinder", "ellipsoid", "sphere"):
            raise ValueError(f"Unsupported or duplicate replacement on {name}")
        source = Path(binding["path"])
        if not source.is_absolute() or source.suffix.lower() != ".ply":
            raise ValueError("Expected an absolute local PLY path")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != binding["sha256"]:
            raise ValueError(f"Geometry checksum mismatch for {name}")
        mesh = trimesh.load(source, process=False, force="mesh")
        rotation = Rotation.from_euler("xyz", binding.get("xyz_deg", [0, 0, 0]), degrees=True)
        mesh.vertices = rotation.apply(mesh.vertices)
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        if not np.isfinite(mesh.vertices).all() or not np.allclose(
            mesh.extents, binding["size_m"], atol=1e-5, rtol=0
        ):
            raise ValueError(f"Invalid dimensions for {name}")
        mesh_name = f"bound_{name}_{digest[:12]}"
        path = folder / (mesh_name + ".stl")
        mesh.export(path)
        ET.SubElement(
            asset,
            "mesh",
            name=mesh_name,
            file="assets/" + path.name,
            scale=" ".join([str(scale)] * 3),
        )
        geom.attrib.pop("size")
        geom.set("type", "mesh")
        geom.set("mesh", mesh_name)
        count, key = 0, None
        owner = root.find(f".//body[@name='object_{obj}']")
        if (
            binding.get("convex_decomposition", True)
            and owner is not None
            and owner.find("freejoint") is not None
            and body in list(owner)
        ):
            from .convex_decomposition import attach_parts, collision_parts

            parts, key = collision_parts(trimesh.load(path, force="mesh"), folder / "collision")
            count = attach_parts(root, body, geom, parts, scale)
        records.append(
            {
                "body": name,
                "sha256": digest,
                "file": source.name,
                "input_size_m": mesh.extents.tolist(),
                "simulation_size_m": (scale * mesh.extents).tolist(),
                "collision_parts": count or 1,
                "decomposition_key": key,
                "motion_source": "vision_proposal",
            }
        )
    return records
