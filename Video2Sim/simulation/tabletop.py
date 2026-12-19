"""Independent checks of a free mesh lifted and returned to its support."""

import numpy as np
from scipy.ndimage import label

LIFT_THRESHOLD_M = 0.025


def lift_peaks(height):
    """Find every contiguous excursion, including those outside annotated windows."""
    rise = height - height[0]
    labels, count = label(rise > LIFT_THRESHOLD_M)
    return [int(np.argmax(np.where(labels == i, rise, -np.inf))) for i in range(1, count + 1)]


def free_object(model, body):
    """Check the source assembly too, before trusting counters for added constraints."""
    import mujoco as mj

    root = model.body_rootid[body]
    joint = model.body_jntadr[root]
    if joint < 0 or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
        return False
    for i, kind in enumerate(model.eq_type):
        if kind not in (mj.mjtEq.mjEQ_WELD, mj.mjtEq.mjEQ_CONNECT):
            continue
        ids = [model.eq_obj1id[i], model.eq_obj2id[i]]
        bodies = model.site_bodyid[ids] if model.eq_objtype[i] == mj.mjtObj.mjOBJ_SITE else ids
        if root in model.body_rootid[bodies]:
            return False
    return True


def reference_evidence(report, states, address):
    """Apply the same whole-clip check in search and final reference replay."""
    if (
        report["active_object_state_writes"]
        or report["object_welds_added"]
        or not report["free_mechanisms"]
    ):
        raise ValueError("Tabletop search requires a free object")
    peaks = lift_peaks(states[:, address + 2])
    expected = sorted(item["peak_frame"] for item in report["tabletop_return"]["lifts"])
    return {
        "level": "L2",
        "scope": "tabletop_reference",
        "peak_frames": peaks,
        "matches_windows": bool(expected and peaks == expected),
    }


def configure_support(model, support):
    """Limit soft settling through a thin, fixed tabletop."""
    table = model.body("object_" + support).id
    if model.body_weldid[table] != 0:
        raise ValueError("Overhand pickup requires a static support")
    ids = np.flatnonzero(model.body_rootid[model.geom_bodyid] == table)
    ids = ids[model.geom_solref[ids, 0] > 0.003]
    model.geom_solref[ids, 0] = 0.003
    model.geom_solmix[ids] = 1000


def audit_return(model, states, times, events, report):
    """Require a physical lift in each phase and visible detachment after placement."""
    import mujoco as mj

    final = next(e for e in events if "tabletop_release" in e or "tabletop_support" in e)
    release = final.get("tabletop_release")
    support = release["destination"] if release else final["tabletop_support"]
    deadline = release["time_s"] if release else times[-1]
    obj = final["target_body"]
    table = model.body("object_" + support).id
    root = model.body_rootid[obj]
    side = final["effector"].split("_")[0]
    data = mj.MjData(model)
    positions, supported, touching = [], [], []
    hand_contact = []
    for state in states:
        data.qpos[:] = state
        mj.mj_forward(model, data)
        others = set()
        for contact in data.contact:
            a, b = model.geom_bodyid[contact.geom]
            if model.body_rootid[a] == root:
                others.add(int(b))
            if model.body_rootid[b] == root:
                others.add(int(a))
        supported.append(any(model.body_rootid[b] == table for b in others))
        touching.append(any(model.body(b).name.startswith(side + "_o6_") for b in others))
        hand_contact.append(any("_o6_" in model.body(b).name for b in others))
        if not positions:
            initial_axis = data.xmat[obj].reshape(3, 3)[:, 2].copy()
        positions.append(data.xpos[obj].copy())
    positions = np.asarray(positions)
    height = positions[:, 2]
    first = next((i for i, hit in enumerate(touching) if hit), None)
    # Allow small settling motions, but reject a moving or already attached start.
    before = positions[:first] - positions[0]
    drift = float(np.linalg.norm(before, axis=1).max(initial=0.0))
    clean_start = bool(first and all(supported[:first]) and drift <= 0.003)
    axis = data.xmat[obj].reshape(3, 3)[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(initial_axis @ axis, -1, 1))))
    lifts = []
    sample = {s["frame"]: s for s in report["held_samples"] if s["effector"] == final["effector"]}
    for event in events:
        if event["target_body"] != obj:
            continue
        start, end = event["start_frame"], event["end_frame"]
        peak = start + int(np.argmax(height[start:end]))
        rise = float(height[peak] - height[0])
        opposition = []
        for frame in range(start, end):
            forces = sample.get(frame, {}).get("normal_force_by_region_n", {})
            opposition.append(
                forces.get("thumb", 0) > 0.05
                and any(
                    forces.get(digit, 0) > 0.05 for digit in ("index", "middle", "ring", "pinky")
                )
            )
        fraction = float(np.mean(opposition))
        lifts.append(
            {
                "event_id": event["event_id"],
                "peak_frame": peak,
                "rise_m": rise,
                "opposed_fraction": fraction,
                "passed": rise > LIFT_THRESHOLD_M
                and not supported[peak]
                and touching[peak]
                and fraction >= 0.9,
            }
        )
    last = max((i for i, hit in enumerate(touching) if hit), default=-1)
    detached = last + 1 if 0 <= last < len(states) - 1 else None
    # Require a return before the next lift, including repeated picks.
    lifts.sort(key=lambda item: item["peak_frame"])
    for i, lift in enumerate(lifts):
        stop = lifts[i + 1]["peak_frame"] if i + 1 < len(lifts) else last + 1
        returned = next(
            (j for j in range(lift["peak_frame"] + 1, stop) if supported[j] and touching[j]), None
        )
        lift["return_frame"] = returned
        lift["passed"] &= returned is not None
    placed = bool(
        detached
        and supported[last]
        and supported[-1]
        and not any(hand_contact[detached:])
        and last >= final["end_frame"] - 2
        and times[detached] <= deadline + 1e-6
        and abs(height[-1] - height[0]) < 0.01
        and tilt < 10
    )
    free = free_object(model, obj)
    return {
        "free_object": free,
        "final_hand_contact": hand_contact[-1],
        "lifts": lifts,
        "source_release_observed": release is not None,
        "first_contact_frame": first,
        "max_precontact_drift_m": drift,
        "initially_free_on_support": clean_start,
        "detachment_frame": detached,
        "final_tilt_deg": tilt,
        "supported_at_start": supported[0],
        "supported_at_end": supported[-1],
        "passed": free
        and clean_start
        and placed
        and bool(lifts)
        and all(l["passed"] for l in lifts),
    }
