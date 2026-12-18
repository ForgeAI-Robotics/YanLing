"""Independent checks of a free mesh lifted and returned to its support."""

import numpy as np


def audit_return(model, states, times, events, report):
    """Require a physical lift in each phase and visible detachment after placement."""
    import mujoco as mj

    final = next(e for e in events if "tabletop_release" in e)
    release = final["tabletop_release"]
    obj = final["target_body"]
    table = model.body("object_" + release["destination"]).id
    side = final["effector"].split("_")[0]
    data = mj.MjData(model)
    height, supported, touching = [], [], []
    for state in states:
        data.qpos[:] = state
        mj.mj_forward(model, data)
        others = set()
        for contact in data.contact:
            a, b = model.geom_bodyid[contact.geom]
            if obj in (a, b):
                others.add(int(b if a == obj else a))
        supported.append(any(model.body_rootid[b] == table for b in others))
        touching.append(any(model.body(b).name.startswith(side + "_o6_") for b in others))
        height.append(float(data.xpos[obj, 2]))
    tilt = float(np.degrees(np.arccos(np.clip(data.xmat[obj, 8], -1, 1))))
    lifts = []
    sample = {s["frame"]: s for s in report["held_samples"] if s["effector"] == final["effector"]}
    for event in events:
        if event["target_body"] != obj:
            continue
        start, end = event["start_frame"], event["end_frame"]
        peak = start + int(np.argmax(height[start:end]))
        rise = height[peak] - height[0]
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
                "passed": rise > 0.025 and not supported[peak] and fraction >= 0.9,
            }
        )
    last = max((i for i, hit in enumerate(touching) if hit), default=-1)
    detached = last + 1 if 0 <= last < len(states) - 1 else None
    placed = bool(
        detached
        and supported[last]
        and supported[-1]
        and last >= final["end_frame"] - 2
        and times[detached] <= release["time_s"] + 1e-6
        and abs(height[-1] - height[0]) < 0.01
        and tilt < 10
    )
    return {
        "lifts": lifts,
        "detachment_frame": detached,
        "final_tilt_deg": tilt,
        "supported_at_start": supported[0],
        "supported_at_end": supported[-1],
        "passed": supported[0] and placed and all(l["passed"] for l in lifts),
    }
