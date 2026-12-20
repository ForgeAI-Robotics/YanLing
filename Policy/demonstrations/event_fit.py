"""Calibrate a reach on the recorded event clock, holding layout and start fixed."""

import numpy as np

from .reference import ease

SCALE = (0.042, 0.052, 0.045, 0.05, 0.06, 0.04, 0.035, 0.022, 0.018, 0.015)


def event_command(model, base, events, params):
    """Bounded arm and trunk correction. Nothing here writes object or root coordinates."""
    x = np.asarray(params, float)
    if x.shape != (len(SCALE),) or not np.isfinite(x).all():
        raise ValueError("Invalid event parameters")
    ticks = np.arange(len(base))
    q = base.copy()
    body = np.zeros(len(q))
    for side, sign in [("left", 1), ("right", -1)]:
        for e in events:
            if e["effector"] != side + "_hand":
                continue
            a = e["start_frame"]
            b = e.get("opening_frame", e["end_frame"])
            if not 0 < a < b < len(q) - 1:
                raise ValueError("Expected approach and recovery on the control clock")
            phase = ease((ticks - a) / (b - a))
            width = min(a, 38)
            envelope = ease((ticks - a + width) / width) * ease(
                (len(q) - 1 - ticks) / min(35, len(q) - 1 - b)
            )
            envelope *= ease((b + 32 - ticks) / 32)
            body = np.maximum(body, envelope)
            for j, offset in (
                ("shoulder_pitch", x[0] + phase * x[1] + sign * x[6]),
                ("shoulder_roll", sign * (x[2] + phase * x[3])),
                ("elbow", x[4] + phase * x[5]),
            ):
                joint = model.joint(f"{side}_{j}_joint")
                index = joint.qposadr[0]
                q[:, index] = np.clip(q[:, index] + envelope * offset, *joint.range)
    if not body.any():
        raise ValueError("Expected hand contacts")
    for name, offset in zip(("yaw", "pitch", "roll"), x[7:], strict=True):
        joint = model.joint(f"waist_{name}_joint")
        index = joint.qposadr[0]
        q[:, index] = np.clip(q[:, index] + body * offset, *joint.range)
    return q


def chair_score(audit, poses, ref):
    """Search objective only. Every accepted candidate still passes the replay gates."""
    from Policy.native.metrics import chair_heading

    err = np.linalg.norm(poses[-1, 58:60] - ref[-1, 58:60])
    yaw = chair_heading(poses[-1]) - chair_heading(ref[-1])
    coverage = min(c["loaded_contact_fraction"] for c in audit["contact_points"])
    return float(
        -350 * err
        - 70 * abs(np.arctan2(np.sin(yaw), np.cos(yaw)))
        + 90 * min(coverage, 0.3)
        + 20 * audit["contact_milestone"]
        + 20 * audit.get("chair", {}).get("docked", False)
        - 10 * len(audit["veto"])
        - 12 * max(0, audit["peak_velocity"] - 8)
        - 1200 * max(0, audit["penetration_m"] - 0.01)
        - 6 * max(0, audit["peak_torso"] - 35)
        - 15 * audit["legs"]["executed_highpass_rms_deg"]
    )
