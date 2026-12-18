"""Compile local assets and validated proposals into a portable MuJoCo scene."""

import copy
import hashlib
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..contracts import write_json


def numbers(values):
    return " ".join(f"{float(v):.10g}" for v in values)


def portable_tree(path, asset_folder, prefix=""):
    path = Path(path)
    root = ET.parse(path).getroot()
    if root.findall("include"):
        raise ValueError("Flatten asset includes before registration")
    compiler = root.find("compiler")
    for kind, key in [("mesh", "meshdir"), ("texture", "texturedir")]:
        base = path.parent / (compiler.get(key, "") if compiler is not None else "")
        for item in root.findall(f"asset/{kind}[@file]"):
            source = (base / item.get("file")).resolve()
            digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
            target = asset_folder / (prefix + digest + "_" + source.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    target.hardlink_to(source)
                except OSError:
                    shutil.copy2(source, target)
            item.set("file", os.path.relpath(target, asset_folder.parent))
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
    return root


def scene_base(robot_xml, output):
    root = portable_tree(robot_xml, output / "assets", "robot_")
    for section in ("keyframe",):
        node = root.find(section)
        if node is not None:
            root.remove(node)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("angle", "radian")
    world = root.find("worldbody")
    if not any(g.get("type") == "plane" for g in world.findall("geom")):
        ET.SubElement(
            world, "geom", name="yanling_floor", type="plane", size="10 10 .1", rgba=".55 .58 .61 1"
        )
    ET.SubElement(
        world, "light", name="yanling_key_light", pos="2 -3 5", dir="-1 1 -2", diffuse=".8 .8 .8"
    )
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", "1280")
    glob.set("offheight", "960")
    return root


def merge_native(root, source, output, scale, ground):
    scene = portable_tree(source, output / "assets", "object_")
    from Text2Video.interaction.assets import configure_pedal_constraints

    configure_pedal_constraints(scene)
    # Preserve source geometry and mechanisms under one similarity transform.
    references = {
        "name",
        "class",
        "childclass",
        "mesh",
        "material",
        "texture",
        "joint",
        "joint1",
        "joint2",
        "body",
        "body1",
        "body2",
        "geom1",
        "geom2",
        "site",
        "site1",
        "site2",
        "tendon",
    }
    for node in scene.iter():
        for key in list(node.attrib):
            if key in references:
                node.set(key, "object_" + node.get(key))
        for key in ("pos", "fromto"):
            if key in node.attrib:
                node.set(key, numbers(np.fromstring(node.get(key), sep=" ") * scale))
        if node.tag in ("geom", "site") and "size" in node.attrib:
            node.set("size", numbers(np.fromstring(node.get("size"), sep=" ") * scale))
        if node.tag == "mesh":
            node.set("scale", numbers(np.fromstring(node.get("scale", "1 1 1"), sep=" ") * scale))
        if "mass" in node.attrib:
            node.set("mass", str(float(node.get("mass")) * scale**3))
        if "diaginertia" in node.attrib:
            node.set(
                "diaginertia", numbers(np.fromstring(node.get("diaginertia"), sep=" ") * scale**5)
            )
    for node in scene.findall("worldbody/body"):
        pos = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
        pos[2] -= ground * scale
        node.set("pos", numbers(pos))
    for tag in ("default", "asset", "worldbody", "equality", "contact"):
        section = scene.find(tag)
        if section is None:
            continue
        target = root.find(tag)
        if target is None:
            target = ET.SubElement(root, tag)
        if tag == "default":
            wrapper = ET.SubElement(target, "default", {"class": "object_defaults"})
            for child in section:
                wrapper.append(copy.deepcopy(child))
            for child in scene.findall("worldbody/body"):
                if not child.get("childclass"):
                    child.set("childclass", "object_defaults")
        else:
            for child in section:
                if tag == "worldbody" and child.tag != "body":
                    continue
                target.append(copy.deepcopy(child))


def native_states(source, path):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(source))
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    if "qpos" in raw:
        states = raw["qpos"]
    elif {"paper_position", "paper_rotation", "native_pedal_lid_states"} <= raw.keys():
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        scalar = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        if len(free) != 1 or len(scalar) != 2 or model.nq != 9:
            raise ValueError("Legacy interaction handoff does not match its native scene")
        n = len(raw["paper_position"])
        states = np.tile(model.qpos0, (n, 1))
        states[:, model.joint("pedal_hinge").qposadr[0]] = raw["native_pedal_lid_states"][:, 0]
        states[:, model.joint("lid_hinge").qposadr[0]] = raw["native_pedal_lid_states"][:, 1]
        addr = model.jnt_qposadr[free[0]]
        states[:, addr : addr + 3] = raw["paper_position"]
        states[:, addr + 3 : addr + 7] = Rotation.from_matrix(raw["paper_rotation"]).as_quat()[
            :, [3, 0, 1, 2]
        ]
    elif "states" in raw:
        states = raw["states"]
    else:
        raise ValueError("Unknown native object-state handoff")
    if states.ndim != 2 or states.shape[1] != model.nq or not np.isfinite(states).all():
        raise ValueError("Invalid source object qpos")
    return model, states


def native_ground_height(model, fallback):
    """Use an explicit source ground plane, never a foot-joint center as the floor."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    heights = [
        float(data.geom_xpos[g, 2])
        for g in range(model.ngeom)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
        and abs(data.geom_xmat[g].reshape(3, 3)[2, 2]) > 0.999
    ]
    if not heights:
        return float(fallback), "estimated_joint_ground_no_explicit_plane"
    return min(heights), "explicit_source_ground_plane"


def native(robot_xml, bundle, body_motion, robot_qpos, output):
    import mujoco

    output.mkdir(parents=True, exist_ok=True)
    root = scene_base(robot_xml, output)
    scale = float(body_motion["smpl_scale"][0])
    joint_ground = float(body_motion["ground_z"][0])
    source, states = native_states(bundle.scene, bundle.object_motion)
    ground, ground_provenance = native_ground_height(source, joint_ground)
    merge_native(root, bundle.scene, output, scale, ground)
    path = output / "scene.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    robot = mujoco.MjModel.from_xml_path(str(robot_xml))
    source, states = native_states(bundle.scene, bundle.object_motion)
    if len(states) != len(robot_qpos):
        raise ValueError("Object/body timelines differ")
    q = np.tile(model.qpos0, (len(states), 1))
    q[:, : robot.nq] = robot_qpos
    for j in range(source.njnt):
        src = source.jnt_qposadr[j]
        dst = model.joint("object_" + source.joint(j).name).qposadr[0]
        kind = source.jnt_type[j]
        width = (
            7
            if kind == mujoco.mjtJoint.mjJNT_FREE
            else 4
            if kind == mujoco.mjtJoint.mjJNT_BALL
            else 1
        )
        q[:, dst : dst + width] = states[:, src : src + width]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            q[:, dst : dst + 3] *= scale
            q[:, dst + 2] -= ground * scale
        elif kind == mujoco.mjtJoint.mjJNT_SLIDE:
            q[:, dst] *= scale
    write_json(
        output / "asset_report.json",
        {
            "method": "native_animation_assets",
            "source_scene": str(bundle.scene),
            "object_scale": scale,
            "source_ground_z": ground,
            "ground_provenance": ground_provenance,
            "umr_foot_joint_ground_z": joint_ground,
            "robot_asset_unchanged": True,
            "geometry_uncertainty": "source simulation asset; not re-inferred from video",
        },
    )
    return model, q


def add_scene_objects(root, spec, scale=1., ground=0.):
    """Compile bounded scene primitives for either human animation or G1."""
    world = root.find("worldbody")
    for obj in spec["objects"]:
        pos = np.array(obj["position_m"]) * scale
        pos[2] -= ground * scale
        top = ET.SubElement(
            world,
            "body",
            name="object_" + obj["id"],
            pos=numbers(pos),
            quat=numbers(obj["quaternion_wxyz"]),
        )
        if obj["mobility"] == "free":
            ET.SubElement(top, "freejoint", name="object_" + obj["id"] + "_free")
        parts = {}
        for i, part in enumerate(obj["parts"]):
            body = ET.SubElement(
                top if i == 0 else parts[part["parent"]],
                "body",
                name="object_" + obj["id"] + "_" + part["id"],
                pos=numbers(np.array(part["position_m"]) * scale),
            )
            parts[part["id"]] = body
            if part.get("joint"):
                j = part["joint"]
                limits = np.array(j["range"]) * (scale if j["type"] == "slide" else 1)
                ET.SubElement(
                    body,
                    "joint",
                    name="object_" + obj["id"] + "_" + part["id"] + "_joint",
                    type=j["type"],
                    axis=numbers(j["axis"]),
                    range=numbers(limits),
                    damping=".1",
                )
            for k, g in enumerate(part["geometry"]):
                size = np.array(g["size_m"]) * scale / 2
                if g["shape"] == "sphere":
                    size = size[:1]
                if g["shape"] in ("cylinder", "capsule"):
                    size = size[[0, 2]]
                if g["shape"] == "capsule":
                    size[1] -= size[0]
                ET.SubElement(
                    body,
                    "geom",
                    name=f"object_{obj['id']}_{part['id']}_{k}",
                    type=g["shape"],
                    size=numbers(size),
                    pos=numbers(np.array(g["position_m"]) * scale),
                    rgba=numbers(g["rgba"]),
                    mass=str(g["mass_kg"] * scale**3),
                    friction=".8 .005 .0001",
                )
        if obj.get("couplings"):
            equality = root.find("equality")
            if equality is None:
                equality = ET.SubElement(root, "equality")
            joint_types = {
                part["id"]: part["joint"]["type"] for part in obj["parts"] if part.get("joint")
            }
            for c in obj["couplings"]:
                dependent, driver = c["dependent_part"], c["driver_part"]
                factor = scale if joint_types[dependent] == "slide" else 1
                ET.SubElement(
                    equality,
                    "joint",
                    name=f"object_{obj['id']}_{dependent}_linkage",
                    joint1=f"object_{obj['id']}_{dependent}_joint",
                    joint2=f"object_{obj['id']}_{driver}_joint",
                    polycoef=numbers([c.get("offset", 0) * factor, c["ratio"], 0, 0, 0]),
                )


def install_reference_bin(root, obj):
    """Replace the visual proxy with the metric WholeBody MJCF at its registered yaw."""
    asset = Path(__file__).resolve().parents[1] / "assets/pedal_bin_real_reference.xml"
    src = ET.parse(asset).getroot()
    prefix = "object_" + obj["id"]
    top = root.find(f"worldbody/body[@name='{prefix}']")
    if {p["id"] for p in obj.get("parts", [])} != {"base", "foot_pedal", "lid"}:
        raise ValueError(f"Measured bin part mapping does not match {obj['id']}")
    proxy = top.find("body")
    top.remove(proxy)
    pos = np.fromstring(top.get("pos"), sep=" ")
    pos[2] = 0.0
    top.set("pos", numbers(pos))
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    for item in list(equality):
        if item.get("joint1") in (prefix + "_lid_joint", prefix + "_foot_pedal_joint"):
            equality.remove(item)
    base = src.find("worldbody/body")
    base.set("name", prefix + "_base")
    # Proposal front is +X. The measured bin front is -Y.
    base.set("quat", numbers([2**-0.5, 0, 0, 2**-0.5]))
    top.append(base)
    for mesh in src.findall("asset/mesh"):
        mesh.set("name", prefix + "_" + mesh.get("name"))
        root.find("asset").append(mesh)
    for geom in base.iter("geom"):
        geom.set("name", prefix + "_" + geom.get("name"))
        if geom.get("mesh"):
            geom.set("mesh", prefix + "_" + geom.get("mesh"))
    for part in base.findall("body"):
        role = "foot_pedal" if part.get("name") == "pedal" else part.get("name")
        part.set("name", prefix + "_" + role)
        part.find("joint").set("name", prefix + "_" + role + "_joint")
        ET.SubElement(
            part,
            "site",
            name=prefix + "_" + role + "_source_axes",
            size=".001",
            rgba="0 0 0 0",
            quat=numbers([2**-0.5, 0, 0, -(2**-0.5)]),
        )
    link = src.find("equality/joint")
    link.attrib.update(
        name=prefix + "_linkage", joint1=prefix + "_lid_joint", joint2=prefix + "_foot_pedal_joint"
    )
    equality.append(link)
    # Named non-colliding sites describe the clear rim inside the original mesh.
    for label, xyz in (("lower", [-0.152, -0.128, 0.028]), ("upper", [0.152, 0.128, 0.526])):
        ET.SubElement(
            base,
            "site",
            name=prefix + "_opening_" + label,
            pos=numbers(xyz),
            size=".001",
            rgba="0 0 0 0",
        )
    return {
        "asset": asset.name,
        "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "physical_scale": 1.0,
    }


def proposed(
    robot_xml, spec, times, body_motion, robot_qpos, output, *, measured_objects=None,
    mesh_bindings=None,
):
    import mujoco

    from .specification import validate

    validate(spec, float(times[-1]))
    output.mkdir(parents=True, exist_ok=True)
    root = scene_base(robot_xml, output)
    scale = float(body_motion["smpl_scale"][0])
    ground = float(body_motion["ground_z"][0])
    add_scene_objects(root, spec, scale, ground)
    measured = {}
    for name, asset in (measured_objects or {}).items():
        matches = [obj for obj in spec["objects"] if obj["id"] == name]
        if asset != "pedal_bin_real_reference" or len(matches) != 1:
            raise ValueError(f"Cannot bind measured asset {asset} to {name}")
        measured[name] = install_reference_bin(root, matches[0])
    geometry = []
    if mesh_bindings:
        from .mesh_binding import bind_meshes

        geometry = bind_meshes(root, mesh_bindings, output, scale)
    path = output / "scene.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    robot = mujoco.MjModel.from_xml_path(str(robot_xml))
    q = np.tile(model.qpos0, (len(times), 1))
    q[:, : robot.nq] = robot_qpos
    for obj in spec["objects"]:
        frames = obj.get("keyframes", [])
        if len(frames) < 2:
            continue
        t = np.array([f["time_s"] for f in frames])
        sample = np.clip(times, t[0], t[-1])
        if obj["mobility"] == "free":
            a = model.joint("object_" + obj["id"] + "_free").qposadr[0]
            points = np.array([f["position_m"] for f in frames]) * scale
            points[:, 2] -= ground * scale
            q[:, a : a + 3] = np.stack(
                [np.interp(sample, t, points[:, i]) for i in range(3)], axis=1
            )
            quat = np.array([f["quaternion_wxyz"] for f in frames])
            q[:, a + 3 : a + 7] = Slerp(t, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))(
                sample
            ).as_quat()[:, [3, 0, 1, 2]]
        for part in obj["parts"]:
            if not part.get("joint"):
                continue
            a = model.joint("object_" + obj["id"] + "_" + part["id"] + "_joint").qposadr[0]
            factor = scale if part["joint"]["type"] == "slide" else 1
            values = [f["joint_values"][part["id"]] * factor for f in frames]
            if obj["id"] in measured:
                # Transfer observed opening phase through the actual linkage.
                pedal = next(p for p in obj["parts"] if p["id"] == "foot_pedal")
                phase = np.clip(
                    [f["joint_values"]["foot_pedal"] / pedal["joint"]["range"][1] for f in frames],
                    0,
                    1,
                )
                driver = model.joint("object_" + obj["id"] + "_foot_pedal_joint")
                ratio = model.eq_data[model.equality("object_" + obj["id"] + "_linkage").id, 1]
                values = phase * driver.range[1] * (ratio if part["id"] == "lid" else 1)
            q[:, a] = np.interp(sample, t, values)
    write_json(
        output / "asset_report.json",
        {
            "method": "director_with_dataset_meshes" if geometry else "validated_director_primitives",
            "dataset_meshes": geometry,
            "measured_objects": measured,
            "object_scale": scale,
            "source_ground_z": ground,
            "robot_asset_unchanged": True,
            "uncertainties": spec["uncertainties"],
            "metric_geometry_verified": False,
            "physical_parameters_calibrated": False,
        },
    )
    return model, q
