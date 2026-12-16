"""Refine a synchronized G1 proposal without a motion controller or retiming."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .surface_repair import toward_surface


def limit_acceleration(values, bound, lower, upper):
    """Project disjoint frame triples onto a second-difference bound in three sweeps."""
    result = np.clip(values, lower, upper)
    if len(result) < 3:
        return result
    bound = np.asarray(bound)
    if np.any(bound <= 0) or np.any(lower > upper):
        raise ValueError("Invalid trajectory bounds")
    for _ in range(800):
        if np.all(np.abs(np.diff(result, n=2, axis=0)) <= bound + 1e-8):
            break
        for offset in range(3):
            mid = np.arange(offset + 1, len(result) - 1, 3)
            diff = result[mid - 1] + result[mid + 1] - 2 * result[mid]
            correction = (diff - np.clip(diff, -bound, bound)) / 6
            result[mid - 1] -= correction
            result[mid] += 2 * correction
            result[mid + 1] -= correction
        np.clip(result, lower, upper, out=result)
    if np.any(np.abs(np.diff(result, n=2, axis=0)) > bound + 1e-6):
        raise ValueError("Joint limits and acceleration exceed local correction budget")
    return result


def _axes(model):
    import mujoco as mj

    root = model.body("pelvis").id
    joints = np.flatnonzero(
        (model.body_rootid[model.jnt_bodyid] == root) & (model.jnt_type == mj.mjtJoint.mjJNT_HINGE)
    )
    links = {}
    for e in range(model.neq):
        if model.eq_type[e] != mj.mjtEq.mjEQ_JOINT or not model.eq_active0[e]:
            continue
        child, parent = model.eq_obj1id[e], model.eq_obj2id[e]
        if child not in joints:
            continue
        if parent not in joints or np.any(model.eq_data[e, 2:5]) or model.eq_data[e, 1] == 0:
            raise ValueError("Expected linear O6 couplings")
        links[child] = (parent, model.eq_data[e, 1], model.eq_data[e, 0])
    drivers = [j for j in joints if j not in links]
    mapping = np.zeros((len(joints), len(drivers)))
    shift = np.zeros(len(joints))
    for i, joint in enumerate(joints):
        parent, scale, bias = links.get(joint, (joint, 1.0, 0.0))
        mapping[i, drivers.index(parent)] = scale
        shift[i] = (
            model.qpos0[model.jnt_qposadr[joint]]
            + bias
            - scale * model.qpos0[model.jnt_qposadr[parent]]
        )
    return joints, np.asarray(drivers), mapping, shift


def refine_reference(
    model, poses, fps, *, body_acceleration=35.0, hand_acceleration=60.0, iterations=12, grips=()
):
    """Bound per-motor edits and resolve local collisions. Reaudit the final task contacts."""
    import mujoco as mj

    q = np.array(poses, dtype=float, copy=True)
    if (
        q.shape != (len(q), model.nq)
        or not np.isfinite(q).all()
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Invalid reference")
    joints, drivers, mapping, offset = _axes(model)
    hand = np.array(["_o6_" in model.joint(j).name for j in drivers])
    arm = np.array(
        [
            any(part in model.joint(j).name for part in ("shoulder", "elbow", "wrist"))
            for j in drivers
        ]
    )
    base = q[:, model.jnt_qposadr[drivers]]
    limit = np.where(hand, 0.12, 0.10)
    low, high = base - limit, base + limit
    accel = np.where(hand, hand_acceleration, body_acceleration) * 0.995 / fps**2
    for i, j in zip(*mapping.nonzero(), strict=True):
        if model.jnt_limited[joints[i]]:
            a, b = (model.jnt_range[joints[i]] - offset[i]) / mapping[i, j]
            low[:, j] = np.maximum(low[:, j], min(a, b))
            high[:, j] = np.minimum(high[:, j], max(a, b))
        accel[j] = min(
            accel[j],
            (hand_acceleration if hand[j] else body_acceleration)
            * 0.995
            / fps**2
            / abs(mapping[i, j]),
        )
    addr = model.jnt_qposadr[joints]
    cols = model.jnt_dofadr[joints]
    root = model.body("pelvis").id
    data = mj.MjData(model)
    ja, jb = np.empty((2, 3, model.nv))
    x = limit_acceleration(base, accel, low, high)
    penalty = np.diag(np.where(hand, 0.022, 0.038))
    surfaces = []
    for grip in grips:
        active = np.asarray(grip["active"], dtype=bool)
        side = grip["side"]
        if active.shape != (len(q),) or side not in {"left", "right"}:
            raise ValueError("Invalid contact track")
        palm = [
            g
            for g, b in enumerate(model.geom_bodyid)
            if model.body(b).name.startswith(side + "_o6_") and model.geom_contype[g]
        ]
        targets = [model.geom(name).id for name in grip["grip_geoms"]]
        if not palm or not targets:
            raise ValueError("No contact surface")
        surfaces.append((active, palm, targets))
    segment = np.empty(6)
    for _ in range(iterations):
        q[:, addr] = x @ mapping.T + offset
        updates = np.zeros_like(x)
        for i, pose in enumerate(q):
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            rows = []
            rhs = []
            for c in data.contact:
                a, b = model.geom_bodyid[c.geom]
                ra, rb = model.body_rootid[[a, b]]
                if root not in (ra, rb):
                    continue
                self_contact = ra == rb
                depth = -c.dist
                allowed = 0.0004 if self_contact or 0 in (a, b) else 0.0015
                if depth <= allowed:
                    continue
                mj.mj_jac(model, data, ja, None, c.pos, a)
                mj.mj_jac(model, data, jb, None, c.pos, b)
                row = c.frame[:3] @ (jb[:, cols] - ja[:, cols]) @ mapping
                # Avoid shifting the whole stance/waist to clear a hand.
                if any("_o6_" in model.body(link).name for link in (a, b)):
                    row[~(hand | arm)] = 0
                if np.linalg.norm(row) > 1e-7:
                    rows.append(row)
                    rhs.append(depth - allowed)
            for active, palm, targets in surfaces:
                if not active[i]:
                    continue
                distance, g, t = min(
                    (mj.mj_geomDistance(model, data, g, t, 0.012, None), g, t)
                    for g in palm
                    for t in targets
                )
                if not -0.0007 < distance < 0.012 or abs(distance) < 1e-9:
                    continue
                mj.mj_geomDistance(model, data, g, t, 0.012, segment)
                point, direction = toward_surface(data, g, t, segment, distance)
                mj.mj_jac(model, data, ja, None, point, model.geom_bodyid[g])
                row = direction @ ja[:, cols] @ mapping
                row[~(hand | arm)] = 0
                rows.append(row)
                rhs.append(distance + 0.0008)
            if rows:
                updates[i] = np.linalg.lstsq(
                    np.vstack([rows, penalty]), np.r_[rhs, -penalty @ (x[i] - base[i])], rcond=None
                )[0]
        if not np.any(updates):
            break
        delta = gaussian_filter1d(
            x - base + 0.7 * np.clip(updates, -0.045, 0.045),
            max(0.6, 0.032 * fps),
            axis=0,
            mode="nearest",
        )
        x = limit_acceleration(base + delta, accel, low, high)
    q[:, addr] = x @ mapping.T + offset
    return q
