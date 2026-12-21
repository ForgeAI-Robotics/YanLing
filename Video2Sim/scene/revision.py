"""Evidence-constrained semantic changes and focused resampling for repair."""

import copy
import json
from pathlib import Path

import numpy as np

from ..contracts import write_json
from ..perception.media import keyframes
from .contact_process import native_catalog
from .director import analyze, analyze_contacts


def validate_revision(current, previous, frame_names):
    if not previous or previous.get("schema") != "yanling.contact-process.v1":
        return
    evidence = current.get("revision_evidence", {})
    required = []
    for side, value in previous["coverage"].items():
        if value["status"] != current["coverage"][side]["status"]:
            required.append(side)
    for old in previous["events"]:
        if old["status"] == "uncertain" or old["confidence"] < 0.7:
            continue
        equivalent = any(
            e["effector"] == old["effector"]
            and e["object"] == old["object"]
            and e["status"] != "uncertain"
            and e["confidence"] >= 0.7
            and e["start_s"] <= old["start_s"] + 0.05
            and e["end_s"] >= old["end_s"] - 0.05
            for e in current["events"]
        )
        if not equivalent:
            required.append(old["id"])
    for key in required:
        item = evidence.get(key, {})
        if (
            not isinstance(item.get("reason"), str)
            or not item["reason"].strip()
            or not item.get("frames")
            or not set(item["frames"]) <= set(frame_names)
        ):
            raise ValueError(
                "Changed or retracted contact needs revision_evidence with reason and supplied frame filenames: "
                + key
            )


def revise_scene(
    previous_scene,
    diagnostic,
    output,
    attempt,
    deadline,
    bundle,
    video,
    times,
    human_joints,
    config,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = json.loads((Path(previous_scene) / "contact_process.json").read_text())
    report = diagnostic.get("assessment", {})
    focus = []
    legs = report.get("physical_screen", {}).get("leg_quality", {})
    for intervals in legs.get("unplanned_lift", {}).values():
        for period in intervals:
            focus.extend([period["start_s"], period["end_s"]])
    for entry in report.get("worst_collisions", []):
        focus.append(entry["time_s"])
    for e in previous.get("events", []):
        focus.extend([e["start_s"], e["end_s"]])
    config = copy.deepcopy(config)
    config["deadline_monotonic"] = deadline
    count = min(
        config.get("max_contact_frames", 48),
        max(16, int(np.ceil(times[-1] * config.get("contact_sample_fps", 2) * (attempt + 1)))),
    )
    images = keyframes(
        video / "frames",
        np.load(video / "time_s.npy"),
        output / "keyframes",
        count=count,
        focus_times=focus,
    )
    # Send diagnostics, never acceptance thresholds to be edited by the model.
    feedback = {
        "failure_codes": diagnostic["failure_codes"],
        "previous_process": previous,
        "executed_leg_quality": legs,
        "worst_collisions": report.get("worst_collisions", []),
        "contact_residuals_m": report.get("contacts", {}).get("contact_residual_m_by_frame", []),
        "unknown_extremities": report.get("contacts", {}).get("unknown_extremities", []),
    }
    write_json(output / "feedback.json", feedback)
    process = analyze_contacts(
        bundle.prompt,
        images,
        float(times[-1]),
        config,
        output / "contact_analysis",
        native_catalog(bundle.scene) if bundle.route == "interaction" else None,
        repair_feedback=feedback,
    )
    write_json(output / "contact_process.json", process)
    if bundle.route == "interaction":
        write_json(
            output / "native.json",
            {
                "scene": str(bundle.scene),
                "object_motion": str(bundle.object_motion),
                "geometry_preserved": True,
            },
        )
    else:
        spec = Path(previous_scene) / "scene_spec.json"
        feedback["previous_scene"] = json.loads(spec.read_text()) if spec.exists() else None
        indices = np.linspace(0, len(times) - 1, min(count, len(times))).astype(int)
        anchors = [
            {
                "time_s": float(times[i]),
                **{
                    name: human_joints[i, j].tolist()
                    for name, j in (
                        ("pelvis_m", 0),
                        ("left_hand_m", 20),
                        ("right_hand_m", 21),
                        ("left_foot_m", 10),
                        ("right_foot_m", 11),
                    )
                },
            }
            for i in indices
        ]
        proposal = analyze(
            bundle.prompt,
            images,
            float(times[-1]),
            config,
            output / "director",
            anchors,
            process,
            repair_feedback=feedback,
        )
        write_json(output / "scene_spec.json", proposal)
    return output
