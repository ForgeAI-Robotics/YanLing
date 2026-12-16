"""Measure actual relative starts, not the global scene randomization."""

import numpy as np


def visible_rays(model, data, root):
    """Sparse first-hit test through the calibrated RGB camera, including occluders."""
    import mujoco as mj

    idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "d435i_head_rgb")
    if idx < 0:
        return None
    fx, fy, cx, cy = model.cam_intrinsic[idx]
    w, h = model.cam_sensorsize[idx]
    if min(w, h, fx, fy) <= 0:
        return None
    camera = data.cam(idx)
    geom = np.empty(1, dtype=np.int32)
    hits = 0
    for v in np.linspace(-0.49, 0.49, 23):
        for u in np.linspace(-0.49, 0.49, 31):
            ray = camera.xmat.reshape(3, 3) @ [(u * w - cx) / fx, (v * h + cy) / fy, -1.0]
            dist = mj.mj_ray(
                model, data, camera.xpos, ray, None, 1, int(model.cam_bodyid[idx]), geom
            )
            if dist >= 0 and model.body_rootid[model.geom_bodyid[geom[0]]] == root:
                hits += 1
    return hits


def measure(model, pose, object_id):
    import mujoco as mj

    data = mj.MjData(model)
    data.qpos[:] = pose
    mj.mj_forward(model, data)
    base = data.body("pelvis")
    obj = model.body_rootid[object_id]
    diff = data.xpos[obj, :2] - base.xpos[:2]
    yaw = np.arctan2(base.xmat[3], base.xmat[0])

    def relative(angle):
        return float((np.degrees(angle - yaw) + 180) % 360 - 180)

    bearing = relative(np.arctan2(diff[1], diff[0]))
    distance = float(np.linalg.norm(diff))
    return {
        "target": model.body(obj).name,
        "distance_m": distance,
        "bearing_deg": bearing,
        "yaw_deg": relative(np.arctan2(data.xmat[obj, 3], data.xmat[obj, 0])),
        "head_rgb_hits": visible_rays(model, data, obj),
        "cell": [int(distance / 0.20), int(np.floor((bearing + 7.5) / 15))],
    }


def primary_target(events):
    # Exclude payloads already in hand when approaching another object.
    eligible = sorted((e for e in events if e["target_body"] > 0), key=lambda e: e["start_frame"])
    for event in eligible:
        if event["start_frame"] or not event["effector"].endswith("_hand"):
            return event["target_body"]
    return None


def coverage(records):
    accepted = [r for r in records if r["accepted"] and "relative_start" in r]
    bins = {}
    for r in accepted:
        s = r["relative_start"]
        key = (s["target"], *s["cell"])
        bins.setdefault(key, []).append(r["name"])
    return [
        {"object": k[0], "distance_bin_20cm": k[1], "bearing_bin_15deg": k[2], "samples": v}
        for k, v in sorted(bins.items())
    ]
