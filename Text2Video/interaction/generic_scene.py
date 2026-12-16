"""A local proposal can build simple assets and a single hand-push phase."""

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.scene.build import add_scene_objects
from Video2Sim.scene.specification import identifier, validate


class UnsupportedPush(ValueError):
    """An explicit request cannot be represented by the local push operator."""


def validate_push_request(prompt):
    """Keep fixed-duration, normal-force plans honest about their capability."""
    text = prompt.casefold()
    positive = re.sub(
        r"\b(?:without|do not|don't|never)\s+(?:using\s+)?(?:the\s+)?"
        r"(?:left[- ](?:hand|palm|arm)|grasp(?:ing)?|walk(?:ing)?)\b",
        "",
        text,
    )
    if re.search(r"\b(?:sideways|laterally|leftwards?|rightwards?|side[- ]to[- ]side|"
                 r"to (?:the |their )?(?:left|right))\b", positive):
        raise UnsupportedPush("Lateral push direction is unsupported by the local normal-force operator")
    if re.search(r"\b(?:left[- ](?:hand|palm|arm)|both hands|two[- ]handed)\b", positive):
        raise UnsupportedPush("The local push operator requires one right palm")
    if re.search(r"\b(?:pull|grasp|pick up|walk|step forward|step back)\b", positive):
        raise UnsupportedPush("The local push operator supports one stationary open-palm push")
    for duration in re.findall(
        r"\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\s*[- ]?seconds?\b",
        positive,
    ):
        if duration != "four" and (not duration[0].isdigit() or float(duration) != 4.):
            raise UnsupportedPush("The local push operator uses a four-second timeline")


def interaction_family(prompt):
    text = prompt.casefold()
    if re.search(r"\b(?:bin|trashbin|trash can|garbage can)\b", text) and re.search(
        r"\b(?:pedal|drop\w*|throw\w*)\b", text
    ):
        return "deposit"
    if re.search(r"\b(?:panel|door|drawer|button|slider|switch|hinge)\b", text):
        return "push"
    return "object"


def validate_push(raw, prompt):
    validate_push_request(prompt)
    if not isinstance(raw, dict):
        raise TypeError("Push planner must return a JSON object")
    if raw.get("supported") is not True:
        raise ValueError(raw.get("reason", "Unsupported task"))
    joints = {"slide": (.025, .32), "hinge": (.12, .8)}
    kind = raw.get("joint")
    if kind not in joints or raw.get("hand") != "right":
        raise ValueError("Only a right palm push on one slider or hinge is supported")
    travel = raw.get("travel")
    if type(travel) not in (float, int) or not joints[kind][0] <= travel <= joints[kind][1]:
        raise ValueError("Motion is outside the supported single-contact travel range")
    label = identifier(raw.get("label"))
    return {"operator": "palm_push", "joint": kind, "travel": float(travel), "label": label}


def geom(shape, size, pos, color, mass):
    return {"shape": shape, "size_m": size, "position_m": pos, "rgba": [*color, 1.],
            "mass_kg": mass}


def compile_push_scene(intent, joints, directory):
    """Place the asset in reach and derive the target from its moving surface."""
    directory.mkdir()
    forward = np.asarray(joints[11] - joints[8], dtype=float)
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    yaw = np.arctan2(-forward[0], forward[1])
    orientation = Rotation.from_rotvec([0, 0, yaw])
    lateral = orientation.apply([1, 0, 0])
    shoulder = joints[17]
    pos = shoulder + .34 * forward
    pos[2] -= .21
    name = intent["label"]
    travel = intent["travel"]
    hinge = intent["joint"] == "hinge"
    finish = [.35, .37, .43]
    panels = [geom("box", [.38, .055, .50], [0., .33, -.09], finish, 5.),
              geom("box", [.075, .075, float(pos[2])], [0., .33, -float(pos[2]) / 2],
                   finish, 4.)]
    if hinge:
        pos -= .13 * lateral
        moved = geom("box", [.35, .028, .42], [.175, .014, 0.], [.42, .46, .52], 1.1)
        anchor = [.22, 0., 0.]
        axis = [0., 0., 1.]
    else:
        moved = geom("box", [.20, .035, .16], [0., .0175, 0.], [.43, .47, .54], .3)
        anchor = [0., 0., 0.]
        axis = [0., 1., 0.]
    obj = {"id": name, "mobility": "articulated", "position_m": pos.tolist(),
           "quaternion_wxyz": orientation.as_quat(scalar_first=True).tolist(), "confidence": 1.,
           "parts": [
               {"id": "base", "position_m": [0., 0., 0.], "geometry": panels},
               {"id": "moving", "parent": "base", "position_m": [0., 0., 0.],
                "joint": {"type": intent["joint"], "axis": axis, "range": [0., travel]},
                "geometry": [moved]},
           ]}
    obj["keyframes"] = [
        {k: obj[k] for k in ("position_m", "quaternion_wxyz")}
        | {"time_s": time, "joint_values": {"moving": value}}
        for time, value in ((0., 0.), (2.5, travel), (4., travel))
    ]
    provenance = {"type": "procedural_proxy", "geometry_calibrated": False,
                  "mass_and_friction_calibrated": False}
    joint_name = f"object_{name}_moving_joint"
    body_name = f"object_{name}_moving"
    geom_name = f"object_{name}_moving_0"
    registry = os.getenv("YANLING_INTERACTION_ASSETS")
    entry = None
    if registry:
        register = Path(registry).resolve()
        entry = json.loads(register.read_text()).get(name)
    root = ET.Element("mujoco", model="human_contact")
    ET.SubElement(root, "compiler", angle="radian")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .05")
    if entry is not None:
        from .registered_asset import add_urdf

        body_name, joint_name, geom_name, anchor, provenance = add_urdf(
            root, entry, register.parent, directory, pos, orientation, intent,
        )
    else:
        spec = {"schema": "yanling.scene.v1", "coordinate_system": "meters_z_up",
                "objects": [obj], "contacts": [], "uncertainties": ["procedural dimensions"]}
        validate(spec, 4.)
        add_scene_objects(root, spec)
    path = directory / "scene.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    return {
        "scene": str(path), "joint": joint_name, "body": body_name, "contact_geom": geom_name,
        "anchor_body_m": anchor, "duration_s": 4., "reach_s": [0.25, 1.30],
        "push_s": [1.35, 2.50], "withdraw_s": [2.60, 3.60],
        "normal_body": provenance.get("normal_body", [0., -1., 0.]),
        "joint_start": provenance.get("joint_start", 0.), "joint_end": provenance.get("joint_end", travel),
        "asset": provenance, "intent": intent,
    }
