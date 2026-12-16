"""Fit one constant approach distance on a fixed scene bearing using actual collision surfaces."""

import numpy as np


def fit_distance(model, poses, object_name, contacts, *, attached=(), radius=0.12):
    import mujoco as mj

    data = mj.MjData(model)
    pelvis = model.body("pelvis").id
    root = model.jnt_qposadr[model.body_jntadr[pelvis]]
    data.qpos[:] = poses[0]
    mj.mj_forward(model, data)
    ray = data.xpos[model.body(object_name).id, :2] - data.xpos[pelvis, :2]
    distance = float(np.linalg.norm(ray))
    if distance <= radius or not contacts or not 0 < radius <= 0.5:
        raise ValueError("Invalid approach interval")
    ray = ray / distance
    robot = model.body_rootid[model.geom_bodyid] == pelvis
    groups = []
    for effector, targets, frames in contacts:
        ids = [
            i
            for i, b in enumerate(model.geom_bodyid)
            if robot[i] and model.geom_contype[i] and model.body(b).name.startswith(effector)
        ]
        frames = np.asarray(frames, dtype=int)
        if (
            not ids
            or not targets
            or not len(frames)
            or frames.min() < 0
            or frames.max() >= len(poses)
        ):
            raise ValueError("Missing effector or invalid contact window")
        groups.append((ids, [model.geom(name).id for name in targets], set(frames.tolist())))

    def translated(delta):
        q = poses.copy()
        q[:, root : root + 2] += delta * ray
        for address, weights in attached:
            q[:, address : address + 2] += np.asarray(weights)[:, None] * delta * ray
        return q

    def audit(delta, stride):
        q = translated(delta)
        gaps = [[] for _ in groups]
        penetration = 0.0
        for i in range(0, len(q), stride):
            data.qpos[:] = q[i]
            mj.mj_fwdPosition(model, data)
            for g, (ids, targets, indices) in enumerate(groups):
                if i in indices:
                    gaps[g].append(
                        min(
                            mj.mj_geomDistance(model, data, a, b, 0.25, None)
                            for a in ids
                            for b in targets
                        )
                    )
            if data.ncon:
                c = data.contact
                pair = c.geom
                mask = (robot[pair[:, 0]] != robot[pair[:, 1]]) & (
                    model.geom_type[pair] != mj.mjtGeom.mjGEOM_PLANE
                ).all(1)
                penetration = max(penetration, float(-c.dist[mask].min(initial=0)))
        cost = (
            float(np.mean([np.mean(np.abs(v)) for v in gaps])) + 0.05 * abs(delta) + 2 * penetration
        )
        return {
            "advance_m": float(delta),
            "cost": cost,
            "peak_penetration_m": penetration,
            "contact_fraction": [float(np.mean(np.asarray(v) <= 0.003)) for v in gaps],
            "median_gap_mm": [float(np.median(v) * 1000) for v in gaps],
        }

    initial = audit(0.0, 1)
    best = initial
    grid = np.unique(
        np.r_[
            np.linspace(-radius, radius, 17),
            np.linspace(-min(0.012, radius), min(0.012, radius), 9),
        ]
    )
    trials = [audit(x, 1) for x in grid]
    for record in trials:
        if (
            record["cost"] < best["cost"]
            and record["peak_penetration_m"] <= initial["peak_penetration_m"] + 1e-7
            and np.all(np.array(record["contact_fraction"]) >= initial["contact_fraction"])
        ):
            best = record
    return translated(best["advance_m"]), {
        "initial_distance_m": distance,
        "initial": initial,
        "selected": best,
        "trials": trials,
    }
