"""Validate the observed-motion reference without synthesizing replacement actions.

Historical grasp/release planners are deliberately excluded from this path.
Failed physical validation is evidence to repair perception/assets/retargeting,
not permission to generate a different hand posture or release schedule.
"""

from pathlib import Path

import numpy as np

from ..contracts import write_json
from .constraints import rollout


def observed_events(model, times, events, grasp):
    """Bind source-confirmed grasp and release to the native free object."""
    import mujoco

    if not grasp or grasp.get("side") not in ("left", "right"):
        return events
    free_objects = [
        j
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        and model.body(model.jnt_bodyid[j]).name.startswith("object_")
    ]
    if len(free_objects) != 1:
        return events
    from .goals import box_container

    body = int(model.jnt_bodyid[free_objects[0]])
    effector = grasp["side"] + "_hand"
    destination = grasp.get("destination")
    opening = grasp.get("opening_start_s")
    matched = [
        e
        for e in events
        if e["effector"] == effector
        and e["target_body"] == body
        and e.get("kind") in ("grasp", "carry")
    ]
    anchor = max(matched, key=lambda event: event["end_frame"] - event["start_frame"], default={})
    selected = [event for event in events if event is not anchor]
    selected.append(
        {
            **anchor,
            "opening_frame": int(
                np.searchsorted(times, grasp["end_s"] if opening is None else opening)
            ),
            "goal_region": box_container(model, "object_" + destination) if destination else None,
            "medial_until_s": grasp.get("medial_until_s"),
            "effector": effector,
            "target_body": body,
            "start_frame": int(np.searchsorted(times, grasp.get("start_s", times[0]))),
            "end_frame": int(np.searchsorted(times, grasp["end_s"])),
            "source": grasp["source"],
            "kind": "grasp",
        }
    )
    return selected


def validate_reference(
    scene, qpos, times, events, output, *, motor_probe=None, motor_policy=None, o6=None
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    q = np.asarray(qpos).copy()
    options = (
        {"motor_policy": motor_policy, "motor_control": o6} if motor_policy is not None else {}
    )
    report, states = rollout(scene, q, times, events, output / "baseline", **options)
    if motor_probe is not None and report["holding_required"]:
        try:
            probe, _ = rollout(
                scene, q, times, events, output / "o6_motor_probe", motor_control=motor_probe
            )
        except (TypeError, ValueError, FloatingPointError, OSError) as exc:
            report["o6_motor_probe"] = {"status": "failed", "error": str(exc)}
        else:
            report["o6_motor_probe"] = {
                "status": "evaluated",
                "report": "o6_motor_probe/physics.json",
                "holding_passed": probe["holding_passed"],
                "hand_tracking_passed": probe["hand_tracking_passed"],
                "release_tracking": probe["release_tracking"],
                "held_contact_fraction": probe["held_contact_fraction"],
                "peak_held_palm_frame_reference_error_m": probe[
                    "peak_held_palm_frame_reference_error_m"
                ],
                "controller": probe["o6_motor_control"],
            }
    report["reference_mutated"] = False
    report["hand_pose_synthesis_allowed"] = False
    write_json(output / "physics.json", report)
    write_json(
        output / "selection.json",
        {
            "selected": "baseline",
            "passed": report["passed"],
            "mode": "validate_observed_reference_only",
            "candidates": [{"candidate": "baseline", "passed": report["passed"]}],
            "human_takeover_required": False,
            "failure_action": "repair_input_evidence_or_asset_model_without_substituting_a_task_policy",
        },
    )
    if motor_policy is not None:
        from shutil import copy2

        copy2(output / "baseline/trajectory.npz", output / "trajectory.npz")
    else:
        np.savez_compressed(output / "trajectory.npz", qpos=states, time_s=times)
    np.savez_compressed(output / "reference.npz", qpos=q, time_s=times)
    return report, states, q
