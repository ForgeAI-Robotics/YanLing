"""Register uncertain movable-object proposals before solving G1 joint angles."""

import numpy as np


def align_mobile(model, poses, events, *, max_shift=0.10):
    """Fit one planar translation per object. Keep source velocities and rotations."""
    import mujoco as mj

    from .contacts import contact_target, effector_point

    groups = {}
    for event in events:
        if (
            event.get("source") != "director_estimate_not_measured_contact"
            or event["confidence"] < 0.7
            or event.get("status") == "uncertain"
            or event.get("kind") == "release"
            or event["effector"] not in ("left_hand", "right_hand")
        ):
            continue
        root = model.body_rootid[event["target_body"]]
        j = model.body_jntadr[root]
        if j < 0 or model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            continue
        start = max(event["start_frame"], 0)
        end = min(event["end_frame"], event.get("opening_frame", len(poses)), len(poses))
        if end - start >= 5:
            groups.setdefault(root, []).append((event, start, end))

    data = mj.MjData(model)
    result = poses.copy()
    evidence = {}
    for root, windows in groups.items():
        samples = []
        for event, start, end in windows:
            offsets = []
            for i in np.linspace(start, end - 1, min(15, end - start), dtype=int):
                data.qpos[:] = poses[i]
                mj.mj_fwdPosition(model, data)
                _, palm = effector_point(model, data, event, {})
                offsets.append((palm - contact_target(data, event))[:2])
            samples.append(np.median(offsets, axis=0))
        # Give short contact phases and both hands equal weight. Prefer the source
        # if a single translation cannot account for all phases.
        samples = np.asarray(samples)
        shift = np.median(samples, axis=0)
        shift *= min(1.0, max_shift / max(np.linalg.norm(shift), 1e-9))
        before = np.linalg.norm(samples, axis=1)
        after = np.linalg.norm(samples - shift, axis=1)
        use = bool(np.mean(after) + 0.005 < np.mean(before) and np.all(after <= before + 0.01))
        joint = model.body_jntadr[root]
        col = model.jnt_qposadr[joint]
        if use:
            result[:, col : col + 2] += shift
        evidence[model.body(root).name] = {
            "applied": use,
            "proposed_shift_xy_m": shift.tolist(),
            "median_residuals_before_m": before.tolist(),
            "median_residuals_trial_m": after.tolist(),
            "event_ids": [e.get("event_id") for e, _, _ in windows],
        }
    return result, evidence


def surface_audit(model, poses, calibration):
    """Measure hand-to-surface distance after the last support correction."""
    import mujoco as mj

    data = mj.MjData(model)
    reports = []
    for entry in calibration:
        if not entry.get("grip_geoms"):
            continue
        prefix = entry["effector"].split("_")[0] + "_o6_"
        hand = [
            g
            for g, b in enumerate(model.geom_bodyid)
            if model.geom_contype[g] and model.body(b).name.startswith(prefix)
        ]
        start, end = entry["start_frame"], entry["end_frame"]
        gaps = []
        for pose in poses[start:end]:
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            gaps.append(
                min(
                    mj.mj_geomDistance(model, data, g, h, 2.0, None)
                    for g in hand
                    for h in entry["grip_geoms"]
                )
            )
        gaps = np.array(gaps)
        reports.append(
            {
                "effector": entry["effector"],
                "start_frame": start,
                "end_frame": end,
                "max_gap_m": float(max(0, gaps.max())),
                "max_overlap_m": float(max(0, -gaps.min())),
                "within_3mm_fraction": float(np.mean(gaps <= 0.003)),
                "touch_fraction": float(np.mean(gaps <= 0)),
            }
        )
    return reports
