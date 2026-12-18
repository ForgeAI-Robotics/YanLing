"""Evaluate published RGB tabletop replays without changing pipeline decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from .artifacts import sha256
from .contracts import SCHEMA, write_json


def measure(model, states, times, events, report, *, name, side, destination="table", expected=1):
    """Check free-object motion, pad loads and table contact on the recorded clock."""
    import mujoco as mj

    if side not in ("left", "right") or type(expected) is not int or expected < 1:
        raise ValueError("Expected a hand side and a positive lift count")
    if (
        times.ndim != 1
        or len(times) < 2
        or states.shape != (len(times), model.nq)
        or not np.isfinite(times).all()
        or not np.isfinite(states).all()
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("Invalid physical trajectory")
    obj = model.body("object_" + name).id
    table = model.body("object_" + destination).id
    root = model.body_rootid
    if obj == table or root[obj] != obj or root[table] != table:
        raise ValueError("Expected distinct root bodies for item and support")
    data = mj.MjData(model)
    support = []
    touching = []
    hand_contact = []
    pos = []
    axes = []
    for qpos in states:
        data.qpos[:] = qpos
        mj.mj_forward(model, data)
        others = set()
        for c in data.contact:
            a, b = model.geom_bodyid[c.geom]
            if root[a] == obj:
                others.add(int(b))
            if root[b] == obj:
                others.add(int(a))
        support.append(any(root[b] == table for b in others))
        touching.append(any("_o6_" in model.body(b).name for b in others))
        hand_contact.append(any(model.body(b).name.startswith(side + "_o6_") for b in others))
        pos.append(data.xpos[obj].copy())
        axes.append(data.xmat[obj].reshape(3, 3)[:, 2].copy())
    h = np.array(pos)[:, 2] - pos[0][2]
    tilt = float(np.degrees(np.arccos(np.clip(axes[0] @ axes[-1], -1.0, 1.0))))
    # Count physical excursions independently of the number of proposed grasp events.
    labels, n = label(h > 0.025)
    peaks = [int(np.argmax(np.where(labels == i, h, -np.inf))) for i in range(1, n + 1)]
    last = max((i for i, hit in enumerate(touching) if hit), default=-1)
    grips = [
        e
        for e in events
        if e["effector"] == side + "_hand"
        and root[e["target_body"]] == obj
        and e.get("kind") in ("grasp", "carry")
    ]
    if any(not 0 <= e["start_frame"] < e["end_frame"] <= len(times) for e in grips):
        raise ValueError("Invalid grasp interval")
    frames = {i for e in grips for i in range(e["start_frame"], e["end_frame"])}
    force = {
        s["frame"]: s["normal_force_by_region_n"]
        for s in report["held_samples"]
        if s["effector"] == side + "_hand" and root[model.body(s["object"]).id] == obj
    }

    def opp(i):
        row = force.get(i, {})
        return row.get("thumb", 0) > 0.05 and any(
            row.get(k, 0) > 0.05 for k in ["index", "middle", "ring", "pinky"]
        )

    fraction = sum(opp(i) for i in frames) / max(len(frames), 1)
    intervals = [range(e["start_frame"], e["end_frame"]) for e in grips]
    opposition = [sum(opp(i) for i in window) / len(window) for window in intervals]
    returns = [
        next((i for i in range(p + 1, b) if support[i]), None)
        for p, b in zip(peaks, peaks[1:] + [last + 1])
    ]
    joint = model.body_jntadr[obj]
    checks = {
        "free_object": bool(
            joint >= 0
            and model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE
            and model.body_weldid[table] == 0
            and report["free_mechanisms"]
            and report["object_welds_added"] == 0
            and report["active_object_state_writes"] == 0
        ),
        "continuous_grip": bool(
            frames
            and report["hold_continuity"]
            and report["holding_continuity_passed"]
            and min(opposition) >= 0.90
        ),
        "lifted": bool(
            support[0]
            and n == expected
            and all(i in frames and not support[i] and hand_contact[i] for i in peaks)
        ),
        "placed_before_release": bool(
            returns
            and all(i is not None and hand_contact[i] for i in returns)
            and 0 <= last < len(states) - 1
            and support[last]
            and hand_contact[last]
            and frames
            and last >= max(frames) - 1
        ),
        "ending_supported": bool(
            support[-1] and not touching[-1] and abs(h[-1]) < 0.01 and tilt < 10
        ),
    }
    if "tabletop_return" in report:
        checks["yanling_tabletop"] = report["tabletop_return"]["passed"]
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "frames": len(times),
        "opposed_fraction": fraction,
        "peak_cm": round(float(max(h)) * 100, 3),
        "peak_frames": peaks,
        "return_frames": returns,
        "last_hand_contact": last,
        "tilt_change_deg": tilt,
        "final_dz_cm": 100 * float(h[-1]),
        "max_penetration_mm": 1000 * report["max_robot_penetration_m"],
        "hand_contact_frames": sum(hand_contact),
        "body_rms_acceleration": report["integrated_motion_quality"][
            "body_rms_acceleration_rad_s2"
        ],
        "hand_rms_acceleration": report["integrated_motion_quality"][
            "hand_rms_acceleration_rad_s2"
        ],
        "autonomous": report["autonomous_balance_verified"],
    }


def evaluate(folder, spec):
    """Read trusted YanLing artifacts, verifying the input and the files used to score."""
    import mujoco as mj

    manifest = json.loads((folder / "result.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unknown result schema")
    row = {"pipeline_status": manifest["status"], "passed": False}
    if not isinstance(manifest.get("files", {}), dict):
        raise TypeError("Invalid file index")
    files = manifest.get("files", {})
    if "physical-trajectory" not in files:
        return {
            **row,
            "outcome": "missing_replay",
            "reason": manifest.get("error") or manifest.get("termination_reason"),
        }
    if manifest["source"]["source_sha256"] != spec["source_sha256"]:
        raise ValueError("Source video digest mismatch")

    def checked(key):
        item = files[key]
        path = (folder / item["path"]).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256(path) != item["sha256"]:
            raise ValueError(f"Invalid artifact: {key}")
        return path

    for key in files:
        if key.startswith("assets/"):
            checked(key)
    report = json.loads(checked("physics").read_text())
    events = json.loads(checked("physical-contacts").read_text())
    model = mj.MjModel.from_xml_path(str(checked("scene")))
    with np.load(checked("physical-trajectory"), allow_pickle=False) as trace:
        metrics = measure(
            model,
            trace["qpos"],
            trace["time_s"],
            events,
            report,
            name=spec["object"],
            side=spec["side"],
            destination=spec.get("support", "table"),
            expected=spec.get("lifts", 1),
        )
    return {**row, "outcome": "evaluated", **metrics}


def batch(plan):
    """Preserve the denominator, including dropped inputs and invalid artifacts."""
    cases = json.loads(plan.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a nonempty array of cases")
    rows = []
    seen = set()
    for spec in cases:
        key = spec["source_sha256"]
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("Invalid source SHA-256")
        if key in seen:
            raise ValueError("Duplicate source video")
        seen.add(key)
        if (
            spec.get("side") not in ("left", "right")
            or not spec.get("object")
            or type(spec.get("lifts", 1)) is not int
            or spec.get("lifts", 1) < 1
        ):
            raise ValueError("Invalid plan object, side or expected lift count")
        folder = plan.parent / spec["results"]
        try:
            result = evaluate(folder, spec)
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
            result = {"passed": False, "outcome": "invalid_artifact", "reason": str(error)}
        rows.append({**spec, **result})
    return {
        "cases": rows,
        "total": len(rows),
        "evaluated": sum(r["outcome"] == "evaluated" for r in rows),
        "passed": sum(r["passed"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    result = batch(args.plan)
    write_json(args.output, result)
    print(f"{result['passed']}/{result['total']} passed, {result['evaluated']} replays evaluated")


if __name__ == "__main__":
    main()
