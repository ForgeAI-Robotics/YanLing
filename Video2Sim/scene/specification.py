"""A bounded declarative scene language, never model-generated executable code."""

import math
import re


def vector(v, n, bound=100):
    if (
        not isinstance(v, list)
        or len(v) != n
        or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            or abs(x) > bound
            for x in v
        )
    ):
        raise ValueError(f"Expected {n} finite bounded numbers")
    return v


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch("[a-z][a-z0-9_]{0,47}", value):
        raise ValueError("Invalid scene identifier")
    return value


def quaternion(value):
    vector(value, 4, 1.01)
    if abs(sum(x * x for x in value) - 1) > 0.02:
        raise ValueError("Quaternion must have unit norm, wxyz")


def validate(spec, duration):
    if spec.get("schema") != "yanling.scene.v1" or spec.get("coordinate_system") != "meters_z_up":
        raise ValueError("Unsupported scene contract/frame")
    objects = spec.get("objects")
    if not isinstance(objects, list) or not 0 <= len(objects) <= 16:
        raise ValueError("Scene allows 0–16 interaction objects")
    names = {}
    for obj in objects:
        name = identifier(obj["id"])
        if name in names:
            raise ValueError("Duplicate object")
        if obj["mobility"] not in ("static", "free", "articulated"):
            raise ValueError("Unknown mobility")
        vector(obj["position_m"], 3, 20)
        quaternion(obj["quaternion_wxyz"])
        if not 0 <= obj["confidence"] <= 1:
            raise ValueError("Invalid observation confidence")
        parts = obj["parts"]
        if not 1 <= len(parts) <= 20:
            raise ValueError("Too many parts")
        seen = set()
        joints = {}
        joint_types = {}
        for i, part in enumerate(parts):
            pid = identifier(part["id"])
            if (
                pid in seen
                or (i == 0 and part.get("parent") is not None)
                or (i > 0 and part.get("parent") not in seen)
            ):
                raise ValueError("Parts must form a rooted parent-before-child tree")
            seen.add(pid)
            vector(part["position_m"], 3, 5)
            joint = part.get("joint")
            if joint:
                if (
                    i == 0
                    or joint["type"] not in ("hinge", "slide")
                    or obj["mobility"] != "articulated"
                ):
                    raise ValueError("Invalid articulated joint")
                vector(joint["axis"], 3, 1)
                if sum(x * x for x in joint["axis"]) < 0.5:
                    raise ValueError("Degenerate joint axis")
                vector(joint["range"], 2, 10)
                if joint["range"][0] >= joint["range"][1]:
                    raise ValueError("Invalid joint bounds")
                joints[pid] = joint["range"]
                joint_types[pid] = joint["type"]
            if not 1 <= len(part["geometry"]) <= 20:
                raise ValueError("Invalid geometry count")
            for geom in part["geometry"]:
                if geom["shape"] not in ("box", "sphere", "cylinder", "capsule", "ellipsoid"):
                    raise ValueError("Unknown geometry primitive")
                vector(geom["size_m"], 3, 10)
                vector(geom["position_m"], 3, 5)
                vector(geom["rgba"], 4, 1)
                if (
                    min(geom["size_m"]) <= 0.001
                    or min(geom["rgba"]) < 0
                    or not 0.00001 <= geom["mass_kg"] <= 10000
                ):
                    raise ValueError("Invalid geometry size/mass/color")
                size = geom["size_m"]
                if geom["shape"] == "sphere" and max(size) - min(size) > 1e-6:
                    raise ValueError("Sphere dimensions must be equal; use ellipsoid otherwise")
                if geom["shape"] in ("cylinder", "capsule") and abs(size[0] - size[1]) > 1e-6:
                    raise ValueError("Circular primitives need equal X/Y diameters")
                if geom["shape"] == "capsule" and size[2] <= size[0]:
                    raise ValueError("Capsule full height must exceed its diameter")
        couplings = obj.get("couplings", [])
        if not isinstance(couplings, list) or len(couplings) > len(joints):
            raise ValueError("Invalid mechanism couplings")
        dependencies = {}
        for coupling in couplings:
            dependent, driver = coupling["dependent_part"], coupling["driver_part"]
            if (
                dependent == driver
                or dependent not in joints
                or driver not in joints
                or dependent in dependencies
                or joint_types[dependent] != joint_types[driver]
            ):
                raise ValueError("Couplings require distinct mechanism joints of the same type")
            try:
                ratio, offset = vector([coupling["ratio"], coupling.get("offset", 0)], 2, 30)
            except ValueError as error:
                raise ValueError("Coupling ratio and offset must be finite and within [-30, 30]") from error
            if ratio == 0:
                raise ValueError("Coupling ratio must be nonzero")
            dependencies[dependent] = (driver, ratio, offset)
        for start in dependencies:
            seen_couplings = {start}
            current = start
            while current in dependencies:
                current = dependencies[current][0]
                if current in seen_couplings:
                    raise ValueError("Mechanism couplings cannot form a cycle")
                seen_couplings.add(current)
        names[name] = seen
        frames = obj.get("keyframes", [])
        if obj["mobility"] != "static" and len(frames) < 2:
            raise ValueError("Moving/articulated objects require temporal state estimates")
        last = -1
        for frame in frames:
            time = frame["time_s"]
            if (
                not isinstance(time, (float, int))
                or not math.isfinite(time)
                or not last < time <= duration + 0.1
            ):
                raise ValueError("Invalid object timeline")
            last = time
            vector(frame["position_m"], 3, 20)
            quaternion(frame["quaternion_wxyz"])
            if obj["mobility"] != "free" and (
                frame["position_m"] != obj["position_m"]
                or frame["quaternion_wxyz"] != obj["quaternion_wxyz"]
            ):
                raise ValueError("Fixed-base object keyframes must preserve the root pose")
            for j, value in frame.get("joint_values", {}).items():
                if j not in joints or not joints[j][0] <= value <= joints[j][1]:
                    raise ValueError("Unknown joint or out-of-range mechanism state")
            if joints.keys() - frame.get("joint_values", {}).keys():
                raise ValueError("Missing articulated state")
            for dependent, (driver, ratio, offset) in dependencies.items():
                values = frame["joint_values"]
                tolerance = 0.02 if joint_types[dependent] == "hinge" else 0.002
                if abs(values[dependent] - (offset + ratio * values[driver])) > tolerance:
                    raise ValueError("Reference keyframes violate a mechanism coupling")
    from .contact_process import EFFECTORS

    names["ground"] = {"floor"}
    for c in spec.get("contacts", []):
        if (
            c["effector"] not in EFFECTORS
            or c["object"] not in names
            or c["part"] not in names[c["object"]]
        ):
            raise ValueError("Unknown contact participant")
        if not 0 <= c["start_s"] < c["end_s"] <= duration + 0.1 or not 0 <= c["confidence"] <= 1:
            raise ValueError("Invalid contact interval/confidence")
        vector(c["point_local_m"], 3, 5)
    if not isinstance(spec.get("uncertainties"), list):
        raise TypeError("Uncertainties must be explicit")
    return spec
