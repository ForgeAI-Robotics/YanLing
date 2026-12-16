"""Apply spatial and temporal changes to a complete contact reference."""

import copy

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from Video2Sim.scene.build import numbers


def parameters(count, seed, attempts):
    """Use the WholeBody stratified sampling method with bounded retry budgets."""
    design = qmc.LatinHypercube(d=10, seed=seed).random(count * attempts)
    for i, row in enumerate(design):
        # Stratify added approach length separately from scene transforms.
        band = i % 3
        low, high = ((0.045, 0.078), (0.16, 0.39), (0.44, 0.86))[band]
        lateral = (0.015, 0.10, 0.20)[band]
        turn = (0, 15, 30)[band]
        forward = low + (high - low) * row[4]
        yield {
            "translation_m": [float(x) for x in 0.36 * (row[:2] - 0.5)],
            "yaw_deg": float(40 * (row[2] - 0.5)),
            "duration_scale": float(0.95 + 0.30 * row[3]),
            "setup_offset_m": [-float(forward), float(lateral * (2 * row[5] - 1))],
            "approach_band": ("near", "medium", "far")[band],
            "turn_deg": float(turn * (2 * row[8] - 1)),
            "width_delta_m": float(0.025 * (2 * row[9] - 1)) if band else 0.0,
            "pickup_offset_m": [float(x) for x in 0.04 * (row[6:] - 0.5)],
        }


def transform(model, tree, qpos, times, contacts, values):
    """Preserve body-local contact anchors and transform world-space support points."""
    import mujoco

    rotation = Rotation.from_euler("z", values["yaw_deg"], degrees=True)
    offset = np.r_[values["translation_m"], 0.0]
    pelvis = model.body("pelvis").id
    root_joint = int(model.body_jntadr[pelvis])
    if root_joint == -1 or model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Augmentation requires a floating G1 pelvis")
    pivot = qpos[0, model.jnt_qposadr[root_joint] : model.jnt_qposadr[root_joint] + 3].copy()
    pivot[2] = 0.0

    def position(point):
        return rotation.apply(point - pivot) + pivot + offset

    def orientation(quat):
        xyzw = np.roll(quat, -1, axis=-1)
        return np.roll((rotation * Rotation.from_quat(xyzw)).as_quat(), 1, axis=-1)

    result = qpos.copy()
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            start = model.jnt_qposadr[j]
            result[:, start : start + 3] = position(result[:, start : start + 3])
            result[:, start + 3 : start + 7] = orientation(result[:, start + 3 : start + 7])

    world = tree.find("worldbody")
    for geom in world.findall("geom"):
        source = model.geom(geom.get("name")).id if geom.get("name") else None
        if geom.get("type") != "plane" or (
            source is not None and not np.allclose(abs(model.geom_quat[source]), [1, 0, 0, 0])
        ):
            raise ValueError("Only a horizontal plane can remain fixed under scene augmentation")
    for body in world.findall("body"):
        bid = model.body(body.get("name")).id
        body.set("pos", numbers(position(model.body_pos[bid])))
        for key in ("euler", "axisangle", "xyaxes", "zaxis"):
            body.attrib.pop(key, None)
        body.set("quat", numbers(orientation(model.body_quat[bid])))

    events = copy.deepcopy(contacts)
    for event in events:
        if event["target_body"] == 0 and "point_local_m" in event:
            event["point_local_m"] = position(np.asarray(event["point_local_m"])).tolist()
    return result, times[0] + (times - times[0]) * values["duration_scale"], events
