"""Import a locally registered fixed-base URDF from a licensed asset source."""

import hashlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from Video2Sim.scene.build import numbers, portable_tree
from Video2Sim.scene.specification import vector


def add_urdf(root, entry, registry_folder, output, position, orientation, intent):
    source = (registry_folder / entry["urdf"]).resolve(strict=True)
    if not entry.get("provenance") or not entry.get("license"):
        raise ValueError("Record the source and license of registered URDF assets")
    urdf = ET.parse(source).getroot()
    # Resolve local resources before import; do not fetch URLs or ROS packages.
    for mesh in urdf.findall(".//mesh[@filename]"):
        file = mesh.get("filename")
        if "://" in file:
            raise ValueError("Resolve URDF package mesh URIs before asset registration")
        mesh.set("filename", str((source.parent / file).resolve(strict=True)))
    local = urdf.find("mujoco")
    if local is None:
        local = ET.SubElement(urdf, "mujoco")
    compiler = local.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(local, "compiler")
    compiler.attrib.update(strippath="false", fusestatic="false")
    asset = output / "source.urdf"
    ET.ElementTree(urdf).write(asset, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(asset))
    joint = model.joint(entry["joint"])
    geom = model.geom(entry["contact_geom"])
    joint_type = {"slide": mujoco.mjtJoint.mjJNT_SLIDE, "hinge": mujoco.mjtJoint.mjJNT_HINGE}
    if model.njnt != 1 or joint.type[0] != joint_type[intent["joint"]]:
        raise ValueError("Registered push assets require exactly one movable joint of the requested type")
    if geom.bodyid[0] != joint.bodyid[0] or geom.type[0] != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError("Register a planar box collision face on the movable link")
    start = float(entry.get("start", 0.))
    direction = entry.get("direction", 1)
    end = start + direction * intent["travel"]
    if direction not in (-1, 1) or not np.isfinite([start, end]).all() or (
        joint.limited[0] and not all(joint.range[0] <= t <= joint.range[1] for t in (start, end))
    ):
        raise ValueError("Requested interaction exceeds the registered joint range")
    anchor = vector(entry["contact_body_m"], 3, 5)
    normal = np.asarray(vector(entry.get("normal_body", [0., -1., 0.]), 3, 1))
    if not np.isclose(np.linalg.norm(normal), 1., atol=.01):
        raise ValueError("Registered contact normal must have unit length")
    xml = output / "imported.xml"
    mujoco.mj_saveLastXML(str(xml), model)
    tree = portable_tree(xml, output / "asset_meshes")
    target_assets = ET.SubElement(root, "asset")
    for item in tree.findall("asset/*"):
        target_assets.append(item)
    mount = ET.SubElement(root.find("worldbody"), "body", name="registered_mount",
                          pos=numbers(position), quat=numbers(orientation.as_quat(scalar_first=True)))
    for item in tree.findall("worldbody/*"):
        mount.append(item)
    return model.body(joint.bodyid[0]).name, joint.name, geom.name, anchor, {
        "type": "registered_urdf", "source": entry["provenance"], "license": entry["license"],
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "joint_start": start, "joint_end": end,
        "normal_body": normal.tolist(), "geometry_calibrated": False,
        "mass_and_friction_calibrated": False,
    }
