"""Ground support estimates from imposed G1 kinematics and interaction loads."""

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull


def derivatives(model, q, t):
    dt = np.diff(t)
    if (
        len(q) != len(t)
        or not np.isfinite(q).all()
        or len(q) < 3
        or np.any(dt <= 0)
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid support clock")
    v = np.empty((len(q) - 1, model.nv))
    for i, h in enumerate(dt):
        mj.mj_differentiatePos(model, v[i], h, q[i], q[i + 1])
    a = 2 * np.diff(v, axis=0) / (dt[1:] + dt[:-1])[:, None]
    return np.vstack([v[0], v[:-1] + 0.5 * dt[:-1, None] * a, v[-1]]), np.vstack([a[0], a, a[-1]])


def root_wrench(model, d, effort, b):
    """Convert a free joint's world force and local torque to the world origin."""
    adr = model.jnt_dofadr[model.body_jntadr[b]]
    force = effort[adr : adr + 3]
    torque = d.xmat[b].reshape(3, 3) @ effort[adr + 3 : adr + 6]
    return force, torque + np.cross(d.xpos[b], force)


def sole_ids(model):
    return [
        np.flatnonzero(
            (model.geom_bodyid == model.body(side + "_ankle_roll_link").id)
            & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        for side in ("left", "right")
    ]


def balance_trace(model, q, t, events=(), *, approach_only=False):
    d = mj.MjData(model)
    v, a = derivatives(model, q, t)
    base = model.body("pelvis").id
    feet = sole_ids(model)
    floor = np.flatnonzero((model.geom_bodyid == 0) & (model.geom_type == mj.mjtGeom.mjGEOM_PLANE))
    if len(floor) != 1 or len(feet[0]) != len(feet[1]) or any(len(f) < 3 for f in feet):
        raise ValueError("Need a level floor and G1 sole spheres")
    if not np.allclose(model.geom_quat[floor[0], 1:3], 0) or model.opt.gravity[2] >= 0:
        raise ValueError("Expected horizontal plane and downward gravity")
    z = model.geom_pos[floor[0], 2]
    effort = np.empty(model.nv)
    com = np.empty((len(q), 3))
    forces = np.zeros_like(com)
    torques = np.zeros_like(com)
    feet_xyz = np.empty((len(q), 2, len(feet[0]), 3))
    loads = np.zeros_like(com)
    supports = [[] for _ in q]
    for i, pose in enumerate(q):
        d.qpos[:] = pose
        d.qvel[:] = v[i]
        d.qacc[:] = a[i]
        mj.mj_kinematics(model, d)
        mj.mj_comPos(model, d)
        mj.mj_comVel(model, d)
        mj.mj_rne(model, d, 1, effort)
        com[i] = d.subtree_com[base]
        f, m = root_wrench(model, d, effort, base)
        forces[i], torques[i] = f, m
        for j, g in enumerate(feet):
            b = model.geom_bodyid[g[0]]
            feet_xyz[i, j] = d.xpos[b] + model.geom_pos[g] @ d.xmat[b].reshape(3, 3).T
            feet_xyz[i, j, :, 2] -= model.geom_size[g, 0] + z
        handled = set()
        for e in events:
            b = e["target_body"]
            if not b or not e["start_frame"] <= i < min(
                e["end_frame"], e.get("opening_frame", len(q))
            ):
                continue
            obj = model.body_rootid[b]
            if obj in handled:
                continue
            handled.add(obj)
            jnt = model.body_jntadr[obj]
            free = jnt >= 0 and model.jnt_type[jnt] == mj.mjtJoint.mjJNT_FREE
            kind = e.get("kind")
            if kind in ("grasp", "carry") and free:
                if (
                    e["start_frame"]
                    and pose[model.jnt_qposadr[jnt] + 2] < q[0, model.jnt_qposadr[jnt] + 2] + 0.005
                ):
                    continue
                load, moment = root_wrench(model, d, effort, obj)
            elif kind == "push" and free:
                # Inertial push with a nominal rolling resistance, once per object.
                load = root_wrench(model, d, effort, obj)[0].copy()
                load[2] = 0
                vel = v[i, model.jnt_dofadr[jnt] : model.jnt_dofadr[jnt] + 2]
                load[:2] += (
                    0.02
                    * model.body_subtreemass[obj]
                    * abs(model.opt.gravity[2])
                    * vel
                    / max(0.03, np.linalg.norm(vel))
                )
                moment = np.cross(
                    0.5
                    * (
                        d.xpos[model.body("left_o6_hand_base_link").id]
                        + d.xpos[model.body("right_o6_hand_base_link").id]
                    ),
                    load,
                )
            elif kind == "press" and model.body_jntadr[b] >= 0:
                joint = model.body_jntadr[b]
                adr = model.jnt_dofadr[joint]
                if "point_local_m" not in e:
                    raise ValueError("Missing press point")
                point = d.xpos[b] + d.xmat[b].reshape(3, 3) @ e["point_local_m"]
                lever = np.cross(point - d.xanchor[joint], [0.0, 0.0, -1.0]) @ d.xaxis[joint]
                tau = effort[adr] + model.dof_damping[adr] * v[i, adr]
                for h in range(model.neq):
                    if (
                        model.eq_type[h] == mj.mjtEq.mjEQ_JOINT
                        and model.eq_obj2id[h] == joint
                        and model.eq_obj1id[h] >= 0
                    ):
                        other = model.jnt_dofadr[model.eq_obj1id[h]]
                        tau += model.eq_data[h, 1] * (
                            effort[other] + model.dof_damping[other] * v[i, other]
                        )
                if abs(lever) < 1e-5:
                    raise ValueError("Invalid pedal moment arm")
                load = np.array([0.0, 0.0, -max(0.0, tau / lever)])
                moment = np.cross(point, load)
                # Extra vertical support requires both a hard stop and actual foot contact.
                upper = model.jnt_range[joint, 1]
                angle = pose[model.jnt_qposadr[joint]]
                if not approach_only and model.jnt_limited[joint] and abs(angle - upper) < 1e-6:
                    mj.mj_fwdPosition(model, d)
                    foot = model.body(e["effector"].replace("_foot", "_ankle_roll_link")).id
                    for c in d.contact:
                        if set(model.geom_bodyid[c.geom]) == {b, foot} and c.dist <= 0:
                            supports[i].append(c.pos[:2].copy())
            else:
                continue
            loads[i] += load
            forces[i] += load
            torques[i] += moment
        if not approach_only and com[i, 2] - z < 0.58:
            mj.mj_fwdPosition(model, d)
            for c in d.contact:
                if floor[0] in c.geom and any(
                    model.body(model.geom_bodyid[g]).name.endswith("_knee_link") for g in c.geom
                ):
                    supports[i].append(c.pos[:2].copy())
    zmp = (np.column_stack((-torques[:, 1], torques[:, 0])) + z * forces[:, :2]) / np.maximum(
        forces[:, 2:], 1.0
    )
    capture = com[:, :2] + np.gradient(com[:, :2], t, axis=0) * np.sqrt(
        np.maximum(0.1, com[:, 2:] - z) / abs(model.opt.gravity[2])
    )
    return com, zmp, capture, feet_xyz, forces, loads, supports


def margin(points, xy):
    """Positive inside. Missing support is always a failure."""
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return np.full(len(xy), -np.inf)
    edges = ConvexHull(points).equations
    return -np.max(xy @ edges[:, :2].T + edges[:, 2], axis=1)


def audit(model, q, t, events, *, prefix=None):
    com, zmp, cp, feet, forces, loads, supports = balance_trace(
        model, q, t, events, approach_only=prefix is not None
    )
    n = prefix or len(q)
    points = []
    double = []
    for i, f in enumerate(feet):
        mask = abs(f[:, :, 2]) <= 0.006
        points.append(np.vstack([f[mask, :2], np.asarray(supports[i]).reshape(-1, 2)]))
        double.append(np.all(mask.sum(axis=1) >= 3))
    margins = []
    for i in range(n):
        stop = min(n, np.searchsorted(t, t[i] + 0.55, side="right"))
        cm, zm = margin(points[i], np.vstack((com[i, :2], zmp[i])))
        future = margin(np.vstack(points[i:stop]), cp[i : i + 1])[0]
        margins.append([cm if double[i] else np.inf, zm, future])
    values = np.array(margins)
    output = {}
    for j, name in enumerate(("double_support_com", "zmp", "capture_preview")):
        x = values[:, j]
        valid = np.flatnonzero(np.isfinite(x))
        peak = int(valid[x[valid].argmin()]) if len(valid) else None
        output[name] = {
            "outside_frames": int((x < 0).sum()),
            "unresolved_frames": int(np.isneginf(x).sum()),
            "worst_m": float(max(0, -x[peak])) if peak is not None else None,
            "worst_frame": peak if peak is not None and x[peak] < 0 else None,
        }
    output.update(
        frames=n,
        double_support_frames=int(sum(double[:n])),
        nonpositive_vertical_frames=int((forces[:n, 2] <= 0).sum()),
        max_load_n=float(np.max(np.linalg.norm(loads[:n], axis=1))),
        friction_required=float(
            np.max(np.linalg.norm(forces[:n, :2], axis=1) / np.maximum(forces[:n, 2], 1.0))
        ),
    )
    output["passed"] = bool(
        output["double_support_frames"]
        and not output["nonpositive_vertical_frames"]
        and output["friction_required"] <= 0.55
        and all(
            output[k]["outside_frames"] == 0
            for k in ("zmp", "capture_preview", "double_support_com")
        )
    )
    return output
