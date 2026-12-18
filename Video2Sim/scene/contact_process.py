"""Video-grounded contact phases drive asset selection and active constraints."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from .specification import identifier

PROMPT = Path(__file__).parents[1] / "prompts/contact_process.txt"
EXTREMITIES = ("left_hand", "right_hand", "left_foot", "right_foot")
EFFECTORS = (
    *EXTREMITIES,
    "left_knee",
    "right_knee",
    "left_elbow",
    "right_elbow",
    "pelvis",
    "torso",
)


def validate_process(value, duration, catalog=None):
    if value.get("schema") != "yanling.contact-process.v1":
        raise ValueError("Unsupported contact-process schema")
    objects = value["objects"]
    names = set()
    if not isinstance(objects, list) or len(objects) > 16:
        raise ValueError("Expected at most 16 interaction objects")
    for obj in objects:
        name = identifier(obj["id"])
        if (
            name == "ground"
            or name in names
            or obj["role"]
            not in ("direct_contact", "interaction_dependency", "uncertain_candidate")
            or not obj["reason"].strip()
        ):
            raise ValueError("Invalid interaction object or missing selection reason")
        if catalog is not None and name not in catalog:
            raise ValueError("Object not present in native asset catalog")
        names.add(name)
    events = value["events"]
    ids = set()
    if not isinstance(events, list) or len(events) > 128:
        raise ValueError("Too many contact events")
    for e in events:
        event_id = identifier(e["id"])
        if event_id in ids:
            raise ValueError("Duplicate contact event ID")
        ids.add(event_id)
        if e["effector"] not in (*EFFECTORS, "other") or e["status"] not in (
            "observed",
            "inferred",
            "uncertain",
        ):
            raise ValueError("Invalid body part or evidence status")
        if e["object"] not in names | {"ground"}:
            raise ValueError("Contact target is not selected for reconstruction")
        identifier(e["part"])
        if e["object"] == "ground" and e["part"] != "floor":
            raise ValueError("Ground part must be floor")
        if (
            catalog is not None
            and e["object"] != "ground"
            and e["part"] not in catalog[e["object"]]
        ):
            raise ValueError("Contact part missing from native asset catalog")
        nums = [e["start_s"], e["end_s"], e["confidence"]]
        if any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
            for x in nums
        ):
            raise ValueError("Contact times/confidence must be finite numbers")
        if not 0 <= e["start_s"] < e["end_s"] <= duration + 0.1 or not 0 <= e["confidence"] <= 1:
            raise ValueError(f"Invalid contact {e.get('id')}. Expected 0 <= start < end <= {duration:.4f} s and confidence in [0,1], received {nums}")
        if (
            e["kind"] not in ("grasp", "touch", "support", "press", "push", "pull", "carry")
            or not e["evidence"].strip()
        ):
            raise ValueError("Missing contact evidence/type")
        image = e.get("image_anchor")
        if image is not None:
            from .specification import vector

            u, v = vector(image["uv_normalized"], 2, 1)
            if not (0 <= u <= 1 and 0 <= v <= 1 and e["start_s"] <= image["time_s"] <= e["end_s"]):
                raise ValueError(
                    "Image contact anchor must lie on the video and in its contact interval"
                )
    releases = value.get("releases", [])
    if not isinstance(releases, list) or len(releases) > 16:
        raise ValueError("Invalid release list")
    grasp_events = {e["id"]: e for e in events if e["kind"] in ("grasp", "carry")}
    seen_releases = set()
    for release in releases:
        grasp_id = identifier(release["grasp_event"])
        grasp = grasp_events.get(grasp_id)
        if grasp is None:
            raise ValueError(
                f"Release references {grasp_id!r}. Only a grasp or carry event can be "
                "released. Preserve a continuous hold across lifting and lowering a "
                "free object. Omit the release if no such hold is visible."
            )
        frame_time = release["time_s"]
        if (
            grasp_id in seen_releases
            or not grasp["effector"].endswith("_hand")
            or release["destination"] not in names - {grasp["object"]}
            or not grasp["start_s"] < frame_time <= duration
            or abs(frame_time - grasp["end_s"]) > 0.6
            or not release["evidence"].strip()
        ):
            raise ValueError(
                "Release needs visible evidence, adjacent grasp, and a known destination"
            )
        seen_releases.add(grasp_id)
    for side in EXTREMITIES:
        assessment = value["coverage"][side]
        if (
            assessment["status"] not in ("observed", "inferred", "none", "unknown")
            or not assessment["evidence"].strip()
        ):
            raise ValueError("Each extremity needs an explicit visibility/contact assessment")
        non_ground = [e for e in events if e["effector"] == side and e["object"] != "ground"]
        if assessment["status"] == "none" and non_ground:
            raise ValueError("Confirmed no-contact contradicts a proposed contact")
        if assessment["status"] == "observed" and not any(
            e["status"] == "observed" for e in non_ground
        ):
            raise ValueError("Observed coverage needs a corresponding visible contact event")
    if not isinstance(value["uncertainties"], list):
        raise TypeError("Uncertainties must be explicit")
    return value


def native_catalog(scene):
    root = ET.parse(scene).getroot()
    return {
        b.get("name"): [n.get("name") for n in b.iter("body") if n.get("name")]
        for b in root.findall("worldbody/body")
        if b.get("name")
    }


def local_native_process(
    model, states, human_joints, times, hand_observed, threshold, grasp, *, observations=None
):
    """Infer contact intervals from synchronized native geometry and human FK."""
    import mujoco
    import numpy as np

    from ..retargeting.contacts import infer_native
    from .build import native_ground_height

    if len(states) != len(times):
        return None
    ground, _ = native_ground_height(model, 0.0)
    raw = (
        observations
        if observations is not None
        else infer_native(
            model, states, human_joints, times, model, 1.0, ground, threshold, hand_observed
        )
    )
    events, objects = [], {}
    dt = float(np.median(np.diff(times)))
    for record in raw:
        body = record["target_body"]
        root = int(model.body_rootid[body])
        obj = model.body(root).name if body else "ground"
        part = model.body(body).name if body else "floor"
        effector = record["effector"]
        joint = model.body_jntadr[body]
        free_object = joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        kind = "support" if body == 0 else "touch"
        if free_object and effector.endswith("_hand") and grasp:
            if effector == f"{grasp.get('side')}_hand":
                kind = "grasp"
        elif body and effector.endswith("_foot") and joint >= 0:
            kind = "press"
        if body:
            objects[obj] = {
                "id": obj,
                "role": "direct_contact",
                "reason": "Native geometry proximity",
            }
        events.append(
            {
                "id": f"native_{len(events):03d}",
                "object": obj,
                "part": part,
                "effector": effector,
                "kind": kind,
                "status": "inferred",
                "confidence": 0.7,
                "start_s": float(times[record["start_frame"]]),
                "end_s": float(times[record["end_frame"]])
                if record["end_frame"] < len(times)
                else float(times[-1]) + min(dt, 0.1),
                "evidence": "Synchronized human joint positions and native object surfaces",
                "point_local_m": record["point_local_m"],
                "surface_normal_local": record["surface_normal_local"],
            }
        )
    if grasp and not any(event["kind"] == "grasp" for event in events):
        return None
    direct = {event["effector"] for event in events if event["object"] != "ground"}
    moving_roots = set()
    for j in range(model.njnt):
        adr = int(model.jnt_qposadr[j])
        width = 3 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        threshold_motion = 0.04 if width == 3 else 0.08
        if np.ptp(states[:, adr : adr + width], axis=0).max() > threshold_motion:
            root = model.body_rootid[model.jnt_bodyid[j]]
            moving_roots.add(model.body(root).name)
    if moving_roots.difference(objects):
        return None
    return validate_process(
        {
            "schema": "yanling.contact-process.v1",
            "source": "local_native_geometry",
            "objects": list(objects.values()),
            "events": events,
            "coverage": {
                side: {
                    "status": "inferred"
                    if side in direct
                    else "unknown"
                    if side.endswith("_hand")
                    and not hand_observed[:, int(side.startswith("right"))].any()
                    else "none",
                    "evidence": "Synchronized native motion and source geometry proximity",
                }
                for side in EXTREMITIES
            },
            "uncertainties": [],
        },
        float(times[-1]),
    )


def bind_scene(spec, process, minimum_confidence=0.7):
    """Reject invented/omitted contacts rather than silently trusting geometry proposals."""
    selected = {o["id"] for o in process["objects"]}
    if {o["id"] for o in spec["objects"]} != selected:
        raise ValueError("Scene objects must match the contact analysis selection")
    source = {e["id"]: e for e in process["events"]}
    mapped = set()
    for c in spec["contacts"]:
        key = c.get("event_id")
        if key not in source or key in mapped:
            raise ValueError("Each geometric contact needs a unique analyzed event")
        e = source[key]
        mapped.add(key)
        for field in ("effector", "object", "part", "start_s", "end_s"):
            if c[field] != e[field]:
                raise ValueError("Scene construction changed the analyzed contact process")
        c.update(
            status=e["status"], confidence=e["confidence"], evidence=e["evidence"], kind=e["kind"]
        )
        if e.get("image_anchor") is not None:
            c["image_anchor"] = e["image_anchor"]
    required = {
        e["id"]
        for e in source.values()
        if e["effector"] in EFFECTORS
        and e["status"] != "uncertain"
        and e["confidence"] >= minimum_confidence
    }
    if required - mapped:
        raise ValueError("Scene omitted a supported high-confidence contact")
    spec["contact_process"] = process
    return spec


def select_native(events, process, model, times, minimum_confidence=0.7):
    """Use geometry for coordinates and visual phases for which contacts may be active."""
    import numpy as np

    selected = []
    matched = set()
    for e in process["events"]:
        if (
            e["status"] == "uncertain"
            or e["confidence"] < minimum_confidence
            or e["effector"] not in EFFECTORS
        ):
            continue
        body = 0 if e["object"] == "ground" else model.body("object_" + e["part"]).id
        for g in events:
            if g["target_body"] != body or g["effector"] != e["effector"]:
                continue
            start = max(g["start_frame"], int(np.searchsorted(times, e["start_s"])))
            end = min(g["end_frame"], int(np.searchsorted(times, e["end_s"], side="right")))
            if end > start:
                selected.append(
                    {
                        **g,
                        "start_frame": start,
                        "end_frame": end,
                        "event_id": e["id"],
                        "kind": e["kind"],
                        "status": e["status"],
                        "confidence": min(g["confidence"], e["confidence"]),
                    }
                )
                matched.add(e["id"])
    return selected, [
        e["id"]
        for e in process["events"]
        if e["status"] != "uncertain"
        and e["confidence"] >= minimum_confidence
        and e["id"] not in matched
    ]


def contact_requirements(events, process, hand_observed, times, missing=()):
    """Assess only observed interaction requirements; absence is not a missing task."""
    import numpy as np

    fractions = {}
    for side, index in (("left_hand", 0), ("right_hand", 1)):
        mask = np.zeros(len(times), bool)
        for event in events:
            if event["effector"] == side:
                mask[event["start_frame"] : event["end_frame"]] = True
        if mask.any():
            fractions[side] = float(hand_observed[mask, index].mean())
    unresolved = list(missing)
    if process:
        for e in process["events"]:
            if (
                e["status"] == "uncertain"
                or e["confidence"] < 0.7
                or e["effector"] not in EFFECTORS
            ):
                unresolved.append(e["id"])
        unknown = [k for k, v in process["coverage"].items() if v["status"] == "unknown"]
    else:
        unknown = []
    return {
        "required_effectors": sorted({e["effector"] for e in events}),
        "contact_hand_observed_fractions": fractions,
        "unresolved_event_ids": sorted(set(unresolved)),
        "unknown_extremities": unknown,
        "contact_evidence_passed": process is not None
        and not unresolved
        and not unknown
        and all(v > 0.5 for v in fractions.values()),
        "no_object_contact_required": bool(
            process is not None and not any(e["object"] != "ground" for e in process["events"])
        ),
    }
