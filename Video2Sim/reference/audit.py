"""Re-measure the scene after support optimization. All intervals are half-open."""

import mujoco as mj
import numpy as np

from ..retargeting.human_prior import tracking_metrics


def geometry(model, poses, original, human, profile):
    rate = profile["rate"]
    d = mj.MjData(model)
    checks = {}
    metrics = {
        "hands": [],
        "skeleton": tracking_metrics(model, poses, human, rate),
        "before_support": tracking_metrics(model, original, human, rate),
    }
    checks["human_directions"] = (
        metrics["skeleton"]["mean_deg"] <= metrics["before_support"]["mean_deg"] + 3
    )
    checks["joint_limits"] = True
    for part, limit in [("body", 35), ("hand", 60)]:
        joints = [
            j
            for j in range(model.njnt)
            if model.body_rootid[model.jnt_bodyid[j]] == model.body("pelvis").id
            and model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
            and ("_o6_" in model.joint(j).name) == (part == "hand")
        ]
        cols = model.jnt_qposadr[joints]
        a = poses[:, cols]
        peak = float(abs(np.diff(a, n=2, axis=0)).max() * rate**2)
        violation = float(
            max(0, np.maximum(a - model.jnt_range[joints, 1], model.jnt_range[joints, 0] - a).max())
        )
        metrics[part] = {"max_accel_rad_s2": peak, "limit_violation_rad": violation}
        checks[part + "_acceleration"] = peak <= limit
        checks["joint_limits"] &= violation < 1e-6
        if part == "hand":
            checks["o6_unchanged"] = np.array_equal(a, original[:, cols])
    peak = 0.0
    hits = {}
    for i, row in enumerate(poses):
        d.qpos[:] = row
        mj.mj_fwdPosition(model, d)
        for c in d.contact:
            pair = tuple(sorted(model.body(b).name for b in model.geom_bodyid[c.geom]))
            hits.setdefault(pair, set()).add(i)
            peak = max(peak, -float(c.dist))
    checks["collision_depth"] = peak < 0.01
    metrics["peak_penetration_mm"] = peak * 1000
    grips = list(profile["grips"])
    if "release" in profile:
        release = profile["release"]
        geoms = [
            model.geom(g).name
            for g, b in enumerate(model.geom_bodyid)
            if b == model.body("reference_paper").id and model.geom_contype[g]
        ]
        grips.append(("right", "reference_paper", geoms, 0, release + 1))

        def local(frame):
            d.qpos[:] = poses[frame]
            mj.mj_fwdPosition(model, d)
            return d.body("bin").xmat.reshape(3, 3).T @ (
                d.body("reference_paper").xpos - d.body("bin").xpos
            )

        start, end = local(release), local(-1)
        contact = hits.get(("pedal", "right_ankle_roll_link"), set())
        bottom = model.geom("bin_bottom").size[:2]
        metrics.update(press_frames=len(contact), release_m=start.tolist(), final_m=end.tolist())
        checks["opening"] = bool(
            contact and poses[release, 58] > 1 and np.all(abs(start[:2]) < bottom)
        )
        checks["deposit"] = bool(
            np.all(abs(end[:2]) < bottom) and 0 < end[2] < profile["rim_height_m"]
        )
    if any(e[1] == "task_water_jug" for e in profile["events"]):
        lift = float(poses[-1, 60] - poses[0, 60])
        knee = len(hits.get(("right_knee_link", "world"), set()))
        metrics.update(lift_m=lift, knee_floor_frames=knee)
        checks["jug_lift_and_kneel"] = lift > 0.2 and knee > 0
    if any(e[2] == "push" for e in profile["events"]):
        checks["chair_reaches_desk"] = any(
            len(poses) - 1 in frames
            for pair, frames in hits.items()
            if "desk" in " ".join(pair) and "chair" in " ".join(pair)
        )
    for side, target, geoms, lo, hi in grips:
        hand = [
            g
            for g, b in enumerate(model.geom_bodyid)
            if model.body(b).name.startswith(side + "_o6_") and model.geom_contype[g]
        ]
        objects = [model.geom(name).id for name in geoms]
        gaps = []
        for pose in poses[lo:hi]:
            d.qpos[:] = pose
            mj.mj_fwdPosition(model, d)
            gaps.append(
                min(mj.mj_geomDistance(model, d, g, h, 0.04, None) for g in hand for h in objects)
            )
        metrics["hands"].append(
            {
                "side": side,
                "target": target,
                "start_frame": lo,
                "end_frame": hi,
                "max_gap_mm": max(gaps) * 1000,
                "within_3mm_fraction": float(np.mean(np.array(gaps) <= 0.003)),
            }
        )
    checks["geometric_contacts"] = bool(grips) and all(
        g["within_3mm_fraction"] == 1 for g in metrics["hands"]
    )
    return checks, metrics
