"""Extract the existing articulated bin and irregular paper without robot/reference motion."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from .scene import sha256 as digest


def geometry_mesh(model, data, geom):
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * model.geom_size[geom])
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        i = model.geom_dataid[geom]
        va, vn = model.mesh_vertadr[i], model.mesh_vertnum[i]
        fa, fn = model.mesh_faceadr[i], model.mesh_facenum[i]
        mesh = trimesh.Trimesh(
            model.mesh_vert[va : va + vn].copy(),
            model.mesh_face[fa : fa + fn].copy(),
            process=False,
        )
    else:
        raise ValueError(f"Unsupported asset geometry type {kind}")
    transform = np.eye(4)
    transform[:3, :3] = data.geom_xmat[geom].reshape(3, 3)
    transform[:3, 3] = data.geom_xpos[geom]
    mesh.apply_transform(transform)
    return mesh


def add_bottle(world, assets):
    """Make a small empty PET bottle with explicit mass and collision geometry."""
    world.remove(world.find("body[@name='reference_paper']"))
    body = ET.SubElement(world, "body", name="reference_bottle", pos="0 0 .8")
    ET.SubElement(body, "freejoint", name="reference_bottle_free")
    # Revolve the base, wall, shoulder, neck and cap as one portable mesh.
    profile = np.array([
        [0, -.068], [.020, -.068], [.026, -.064], [.027, -.055],
        [.024, -.029], [.026, -.009], [.027, .015], [.025, .030],
        [.019, .042], [.011, .052], [.011, .060], [.013, .061],
        [.013, .068], [0, .068],
    ])
    mesh = trimesh.creation.revolve(profile, sections=32)
    if not mesh.is_watertight:
        raise ValueError("Bottle geometry must be closed")
    numbers = lambda array: " ".join(map(str, array.reshape(-1)))
    ET.SubElement(assets, "mesh", name="cola_bottle", vertex=numbers(mesh.vertices),
                  face=numbers(mesh.faces))
    ET.SubElement(body, "inertial", pos="0 0 0", mass=".018",
                  diaginertia=".000029 .000029 .0000065")
    ET.SubElement(body, "geom", name="bottle_surface", type="mesh", mesh="cola_bottle",
                  rgba=".48 .09 .036 1", friction=".85 .006 .0003",
                  solref=".006 1", solimp=".95 .995 .001")
    ET.SubElement(body, "geom", name="bottle_label", type="cylinder",
                  size=".0275 .023", pos="0 0 -.006", rgba=".82 .025 .025 1",
                  contype="0", conaffinity="0", mass="0")


def add_can(world, assets):
    """Build a closed mesh of a 53 mm by 115 mm slim aluminum beverage can."""
    world.remove(world.find("body[@name='reference_paper']"))
    profile = np.array([
        [0, -.0575], [.021, -.0575], [.024, -.056], [.0265, -.052],
        [.0265, .049], [.025, .053], [.025, .055], [.0248, .0575],
        [.023, .0575], [.022, .0558], [0, .0558],
    ])
    mesh = trimesh.creation.revolve(profile, sections=32)
    if not mesh.is_watertight:
        raise ValueError("Can mesh must be closed")
    ET.SubElement(assets, "mesh", name="cola_can",
                  vertex=" ".join(map(str, mesh.vertices.flat)), face=" ".join(map(str, mesh.faces.flat)))
    body = ET.SubElement(world, "body", name="reference_can", pos="0 0 .8")
    ET.SubElement(body, "freejoint", name="reference_can_free")
    ET.SubElement(body, "inertial", pos="0 0 0", mass=".012", diaginertia=".000016 .000016 .0000042")
    ET.SubElement(body, "geom", name="can_surface", type="mesh", mesh="cola_can",
                  rgba=".82 .025 .025 1", friction=".7 .005 .0003",
                  solref=".006 1", solimp=".95 .995 .001")


def configure_pedal_constraints(root):
    """Configure the articulated limits and passive linkage in a native bin asset."""
    linkage = root.find("equality/joint[@name='pedal_to_lid']")
    if linkage is None:
        return False
    drive = root.find(".//joint[@name='pedal_hinge']")
    driven = root.find(".//joint[@name='lid_hinge']")
    if (drive is None or driven is None or linkage.get("joint1") != driven.get("name")
            or linkage.get("joint2") != drive.get("name")):
        raise ValueError("Invalid passive pedal-to-lid linkage")
    linkage.set("solref", ".004 1")
    linkage.set("solimp", ".98 .999 .001")
    drive.attrib.setdefault("armature", "0.01")
    for hinge in (drive, driven):
        hinge.set("solreflimit", ".004 1")
        hinge.set("solimplimit", ".98 .999 .001")
    # The hinge limit is the lid seat. Suppress redundant lid-shell contacts
    # while preserving collisions with the hand, carried object, and floor.
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    if not any({item.get("body1"), item.get("body2")} == {"bin", "lid"}
               for item in contact.findall("exclude")):
        ET.SubElement(contact, "exclude", body1="bin", body2="lid")
    return True


def calibrate_pedal_linkage(root):
    """Keep the passive transmission clear of the floor throughout its travel."""
    if not configure_pedal_constraints(root):
        raise ValueError("Expected a passive pedal-to-lid linkage")
    pedal = root.find("worldbody/body[@name='bin']/body[@name='pedal']")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    joint = model.joint("pedal_hinge").id
    geom = model.geom("pedal_geom").id
    floor = min([float(model.geom_pos[g, 2]) for g in range(model.ngeom)
                 if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE] or [0.0])
    bottom = np.inf
    for angle in np.linspace(*model.jnt_range[joint], 65):
        data.qpos[model.jnt_qposadr[joint]] = angle
        mujoco.mj_kinematics(model, data)
        extent = np.abs(data.geom_xmat[geom].reshape(3, 3)[2]) @ model.geom_size[geom]
        bottom = min(bottom, data.geom_xpos[geom, 2] - extent)
    clearance = max(.002, .4 * model.geom_size[geom, 2])
    shift = max(0., floor + clearance - bottom)
    if shift:
        position = np.fromstring(pedal.get("pos"), sep=" ")
        position[2] += shift
        pedal.set("pos", " ".join(map(str, position)))
    return {"floor_clearance_m": float(bottom + shift - floor),
            "pedal_hinge_raise_m": float(shift), "passive_lid_hinge_seat": True}


def export(scene, output, *, object_kind="paper"):
    scene, output = Path(scene).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    tree = ET.parse(scene)
    root = tree.getroot()
    root.set("model", f"human_reference_articulated_bin_{object_kind}")
    world = root.find("worldbody")
    for child in list(world):
        if child.tag == "body" and child.get("name") not in ("bin", "reference_paper"):
            world.remove(child)
    for name in ("actuator", "sensor", "contact", "keyframe", "tendon"):
        for item in root.findall(name):
            root.remove(item)
    equality = root.find("equality")
    for item in list(equality):
        if item.get("name") != "pedal_to_lid":
            equality.remove(item)
    bin_body = world.find("body[@name='bin']")
    bin_body.set("pos", "0 0 0")
    bin_body.set("quat", "1 0 0 0")
    world.find("body[@name='reference_paper']").set("pos", "0 0 .8")
    assets = root.find("asset")
    if object_kind == "bottle":
        add_bottle(world, assets)
    elif object_kind == "can":
        add_can(world, assets)
    elif object_kind != "paper":
        raise ValueError(f"Unknown carried item {object_kind}")
    object_body = f"reference_{object_kind}"
    # Keep native bin geometry and only the selected carried item's meshes.
    used = {g.get("mesh") for g in world.findall(".//geom") if g.get("mesh")}
    for item in list(assets):
        if item.tag == "mesh" and item.get("name") not in used:
            assets.remove(item)
    mechanism = calibrate_pedal_linkage(root)
    target = output / "scene.xml"
    tree.write(target, encoding="unicode")
    (output / "mechanism.json").write_text(json.dumps(mechanism, indent=2) + "\n")
    model = mujoco.MjModel.from_xml_path(str(target))
    if (model.nu, model.neq, model.nq) != (0, 1, 9):
        raise ValueError("Expected lid+pedal+paper free joint and only the native gear")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    arrays, parts = {}, {}
    for part, body_name in [
        ("bin", "bin"),
        ("lid", "lid"),
        ("pedal", "pedal"),
        ("paper", object_body),
    ]:
        body = model.body(body_name).id
        selected = [
            g for g in np.flatnonzero(model.geom_bodyid == body)
            if model.geom_rgba[g, 3] > 0 and model.geom(g).name != "bottle_label"
        ]
        meshes = [geometry_mesh(model, data, g) for g in selected]
        if not meshes:
            raise ValueError(f"No visible geometry for {part}")
        mesh = trimesh.util.concatenate(meshes)
        if part == "paper":
            mesh.apply_translation(-data.xpos[body])
        parts[part] = mesh
        arrays[part + "_vertices"] = np.asarray(mesh.vertices)
        arrays[part + "_faces"] = np.asarray(mesh.faces)
    closed_bin = trimesh.util.concatenate([parts[p] for p in ("bin", "lid", "pedal")])
    # Dense triangle surface avoids a sparse corner-only geometry condition.
    vertices, faces = trimesh.remesh.subdivide_to_size(
        closed_bin.vertices, closed_bin.faces, max_edge=0.018, max_iter=7
    )
    dense = trimesh.Trimesh(vertices, faces, process=False)
    center = dense.vertices.mean(0)
    dense.apply_translation(-center)
    dense.export(output / "bin_closed.ply")
    parts["paper"].export(output / "paper.ply")
    np.savez_compressed(output / "geometry.npz", **arrays, bin_mesh_center=center,
                        object_kind=np.array(object_kind))
    boxes = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in [model.body(p).id for p in ("bin", "lid", "pedal")]:
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                raise ValueError("Analytic SDF requires the actual box assembly")
            boxes.append(
                {
                    "name": model.geom(g).name,
                    "center": (data.geom_xpos[g] - center).tolist(),
                    "rotation": data.geom_xmat[g].reshape(3, 3).tolist(),
                    "half_size": model.geom_size[g].tolist(),
                }
            )
    pedal = model.geom("pedal_geom").id
    top = data.geom_xpos[pedal] + data.geom_xmat[pedal].reshape(3, 3) @ np.array(
        [0, 0, model.geom_size[pedal, 2]]
    )
    meta = {
        "source_scene": str(scene),
        "source_scene_sha256": digest(scene),
        "scene_sha256": digest(target),
        "coordinate_system": "meters, Z-up, bin base at world origin",
        "bin_mesh_center": center.tolist(),
        "closed_box_assembly": boxes,
        "pedal_top_center_m": top.tolist(),
        "lid_to_pedal_polynomial": model.eq_data[0, :5].tolist(),
        "joints": {
            name: {
                "qpos_address": int(model.jnt_qposadr[model.joint(name).id]),
                "range": model.jnt_range[model.joint(name).id].tolist(),
            }
            for name in ("lid_hinge", "pedal_hinge")
        },
        "paper_qpos_address": int(model.jnt_qposadr[model.joint(object_body + "_free").id]),
        "paper_mass_kg": float(model.body_mass[model.body(object_body).id]),
        "object_kind": object_kind,
        "object_representation": {
            "paper": "existing irregular crumpled mesh",
            "bottle": "procedural empty cola bottle",
            "can": "procedural empty aluminum cola can",
        }[object_kind],
        "model_predicts_articulation": False,
        "dynamic_task_verified": False,
        "note": "Asset extraction only. No human or robot reference trajectory was imported.",
    }
    (output / "assets.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "nq": model.nq,
                "nv": model.nv,
                "bin_condition_vertices": len(dense.vertices),
                "paper_vertices": len(parts["paper"].vertices),
            }
        )
    )


def foot_marker_indices(vertices, joints, ankle, toe):
    distances = np.minimum(
        np.linalg.norm(vertices - joints[ankle], axis=1),
        np.linalg.norm(vertices - joints[toe], axis=1),
    )
    other_ankle, other_toe = (8, 11) if ankle == 7 else (7, 10)
    other_distance = np.minimum(
        np.linalg.norm(vertices - joints[other_ankle], axis=1),
        np.linalg.norm(vertices - joints[other_toe], axis=1),
    )
    mask = (
        (distances <= other_distance)
        & (distances < 0.20)
        & (vertices[:, 2] < joints[ankle, 2] + 0.04)
    )
    candidates = np.flatnonzero(mask)
    if len(candidates) < 12:
        raise ValueError("Unable to identify the human foot surface")
    forward = joints[toe] - joints[ankle]
    forward[2] = 0
    forward /= max(np.linalg.norm(forward), 1e-8)
    lateral = np.cross([0, 0, 1.0], forward)
    points = vertices[candidates] - joints[ankle]
    xy = np.stack([points @ forward, points @ lateral], axis=-1)
    lower, extent = xy.min(0), np.maximum(np.ptp(xy, axis=0), 0.01)
    selected_vertices = []
    for longitudinal in (0.05, 0.18, 0.32, 0.46, 0.60, 0.74, 0.88, 0.97):
        for width in (0.10, 0.30, 0.50, 0.70, 0.90):
            target_xy = lower + extent * [longitudinal, width]
            near = np.argsort((((xy - target_xy) / extent) ** 2).sum(-1))[
                : max(4, len(candidates) // 64)
            ]
            vertex = int(candidates[near[np.argmin(vertices[candidates[near], 2])]])
            if vertex not in selected_vertices:
                selected_vertices.append(vertex)
    return selected_vertices
