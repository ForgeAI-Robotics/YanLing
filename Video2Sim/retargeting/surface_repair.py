"""Repair arm and optional O6 motor targets without changing scene motion."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def toward_surface(data, first, second, segment, distance):
    """Orient a signed closest-point segment from the hand toward a convex surface."""
    direction = (segment[3:] - segment[:3]) / distance
    # Some geometry pairs return witnesses in collision dispatch order.
    if direction @ (data.geom_xpos[second] - data.geom_xpos[first]) < 0:
        return segment[3:], -direction
    return segment[:3], direction


def repair_arm(
    model,
    q,
    side,
    target,
    grip_geoms,
    active,
    hz,
    *,
    adapt_digits=False,
    blend=None,
    raw_witness_order=False,
):
    import mujoco as mj

    if blend is not None:
        blend = np.asarray(blend, float)
        if blend.shape != (len(q),) or not np.all((blend >= 0) & (blend <= 1)):
            raise ValueError("Invalid contact blending weights")
    d = mj.MjData(model)
    ids = np.array(
        [
            j
            for j in range(model.njnt)
            if model.joint(j).name.startswith(
                (side + "_shoulder_", side + "_elbow_", side + "_wrist_")
            )
        ]
    )
    if hz <= 0 or len(ids) != 7 or len(active) != len(q) or not np.any(active):
        raise ValueError("Invalid arm or grip window")
    if adapt_digits:
        fingers = [j for j in range(model.njnt) if model.joint(j).name.startswith(side + "_o6_")]
        ids = np.r_[ids, np.asarray(fingers, dtype=int)]
    # Map independent motor corrections to the linked O6 joints.
    coupling = {}
    if adapt_digits:
        for e in range(model.neq):
            if model.eq_type[e] != mj.mjtEq.mjEQ_JOINT:
                continue
            child, parent = model.eq_obj1id[e], model.eq_obj2id[e]
            if child in fingers and parent in fingers:
                if np.any(model.eq_data[e, 2:5]):
                    raise ValueError("Expected a linear finger linkage")
                coupling[child] = (parent, model.eq_data[e, 1])
    motors = [j for j in ids if j not in coupling]
    mapping = np.zeros((len(ids), len(motors)))
    for i, joint in enumerate(ids):
        parent, scale = coupling.get(joint, (joint, 1.0))
        mapping[i, motors.index(parent)] = scale
    cols = model.jnt_dofadr[ids]
    addr = model.jnt_qposadr[ids]
    palm = model.body(side + "_o6_hand_base_link").id
    other = model.body_rootid[model.geom_bodyid] == model.body_rootid[model.body(target).id]
    hand = np.array([model.body(b).name.startswith(side + "_o6_") for b in model.geom_bodyid]) & (
        model.geom_contype != 0
    )
    grips = [model.geom(int(n) if isinstance(n, np.integer) else n).id for n in grip_geoms]
    digits = np.flatnonzero(hand)
    jac = np.empty((3, model.nv))
    jr = np.empty_like(jac)
    initial = q[:, addr]
    lo, hi = model.jnt_range[ids].T
    delta = np.zeros((len(q), len(motors)))
    limits = np.where(np.arange(len(motors)) < 7, 0.15 if adapt_digits else 0.10, 0.32)
    lower = np.broadcast_to(-limits, delta.shape).copy()
    upper = np.broadcast_to(limits, delta.shape).copy()
    for row, col in zip(*mapping.nonzero()):
        bounds = (np.array([[lo[row]], [hi[row]]]) - initial[:, row]) / mapping[row, col]
        lower[:, col] = np.maximum(lower[:, col], bounds.min(axis=0))
        upper[:, col] = np.minimum(upper[:, col], bounds.max(axis=0))
    if np.any(lower > upper + 1e-8):
        raise ValueError("No feasible linked joint correction")
    penalty = np.diag(np.where(np.arange(len(motors)) < 7, 0.023 if adapt_digits else 0.024, 0.009))

    def evaluate(delta, solve):
        updates = np.zeros_like(delta)
        depths = []
        gaps = []
        for i, pose in enumerate(q):
            d.qpos[:] = pose
            d.qpos[addr] += mapping @ delta[i]
            mj.mj_fwdPosition(model, d)
            rows = []
            rhs = []
            depth = 0.0
            for c in d.contact:
                a, b = c.geom
                if other[a] and hand[b]:
                    sign, body = 1, model.geom_bodyid[b]
                elif other[b] and hand[a]:
                    sign, body = -1, model.geom_bodyid[a]
                else:
                    continue
                depth = max(depth, -c.dist)
                if c.dist < -0.0004:
                    mj.mj_jac(model, d, jac, None, c.pos, body)
                    rows.append(sign * c.frame[:3] @ (jac[:, cols] @ mapping))
                    rhs.append(-c.dist - 0.0004)
            depths.append(depth)
            if active[i]:
                segment = np.empty(6)
                dist, a, b = min(
                    (mj.mj_geomDistance(model, d, a, b, 0.25, None), a, b)
                    for a in digits
                    for b in grips
                )
                gaps.append(dist)
                if dist > 0:
                    mj.mj_geomDistance(model, d, a, b, 0.25, segment)
                    if raw_witness_order:
                        # Reproduce the pre-projection seed of the December recordings only.
                        mj.mj_jac(model, d, jac, None, segment[:3], model.geom_bodyid[a])
                        rows.append((segment[3:] - segment[:3]) @ (jac[:, cols] @ mapping) / dist)
                    else:
                        point, direction = toward_surface(d, a, b, segment, dist)
                        mj.mj_jac(model, d, jac, None, point, model.geom_bodyid[a])
                        rows.append(direction @ (jac[:, cols] @ mapping))
                    rhs.append(dist + 0.0002)
            if solve and rows:
                mj.mj_jacBody(model, d, jac, jr, palm)
                mat = np.vstack([rows, 0.045 * (jr[:, cols] @ mapping), penalty])
                error = np.r_[rhs, -0.045 * (jr[:, cols] @ mapping) @ delta[i], -penalty @ delta[i]]
                updates[i] = np.linalg.lstsq(mat, error, rcond=None)[0]
        return updates, {
            "worst_mm": float(max(depths) * 1000),
            "p90_mm": float(np.percentile(depths, 90) * 1000),
            "near_fraction": float(np.mean(np.array(gaps) <= 0.003)),
            "max_gap_mm": float(max(gaps) * 1000),
        }

    best = delta.copy()
    trials = []
    selected = 0
    for iteration in range(18 if adapt_digits else 10):
        move, report = evaluate(delta, True)
        trials.append(report)
        if (
            report["worst_mm"] < trials[selected]["worst_mm"]
            and report["p90_mm"] <= trials[0]["p90_mm"]
            and report["near_fraction"] >= trials[0]["near_fraction"]
        ):
            best = delta.copy()
            selected = iteration
        delta = gaussian_filter1d(
            delta + 0.65 * np.clip(move, -0.08, 0.08), max(0.6, 0.035 * hz), axis=0
        )
        delta = np.clip(delta, lower, upper)
        if blend is not None:
            delta *= blend[:, None]
    result = q.copy()
    result[:, addr] += best @ mapping.T
    return result, {
        "trials": trials,
        "selected": selected,
        "max_change_deg": float(np.degrees(abs(best).max())),
    }
