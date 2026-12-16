"""Collision clearance for arm joints that are free to follow the reference."""

from copy import copy

import numpy as np
from scipy.optimize import minimize

from .temporal import smooth_columns


def project_idle_arms(model, qpos, times, events, *, clearance=.003):
    """Project free arm poses to separated robot geometry without moving task contacts."""
    import mujoco

    passive = np.ones((len(times), 2), dtype=bool)
    padding = max(1, round(.20 / np.median(np.diff(times))))
    sides = ("left", "right")
    for event in events:
        side, _, part = event["effector"].partition("_")
        if side in sides and part in ("hand", "elbow") and event.get("confidence", 1.) >= .5:
            start = max(0, event["start_frame"] - padding)
            end = min(len(times), event["end_frame"] + padding)
            passive[start:end, sides.index(side)] = False

    arms = []
    body_side = np.full(model.nbody, -1, dtype=int)
    for index, side in enumerate(sides):
        prefixes = tuple(f"{side}_{part}_" for part in ("shoulder", "elbow", "wrist"))
        joints = np.array([
            j for j in range(model.njnt)
            if model.joint(j).name.startswith(prefixes)
            and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        ], dtype=int)
        if not len(joints):
            return qpos, {"enabled": False}
        shoulder = model.jnt_bodyid[joints[0]]
        for body in range(shoulder, model.nbody):
            parent = body
            while parent > shoulder:
                parent = model.body_parentid[parent]
            if parent == shoulder:
                body_side[body] = index
        arms.append(joints)
    ranges = model.jnt_range.copy()
    ranges[~model.jnt_limited.astype(bool)] = [-np.inf, np.inf]

    # Query near contacts on a separate model. The physical replay keeps
    # the original collision margins and material parameters.
    query = copy(model)
    query.geom_margin[:] = np.maximum(query.geom_margin, clearance + .003)
    query.pair_margin[:] = np.maximum(query.pair_margin, clearance + .003)
    data = mujoco.MjData(query)
    jac_a, jac_b = (np.zeros((3, model.nv)) for _ in range(2))

    def constraints(state, idle, dofs=None):
        data.qpos[:] = state
        mujoco.mj_kinematics(query, data)
        mujoco.mj_collision(query, data)
        pairs = {}
        for contact in data.contact[:data.ncon]:
            a, b = model.geom_bodyid[contact.geom]
            involved = body_side[[a, b]]
            if any(side >= 0 and idle[side] for side in involved):
                key = (int(a), int(b))
                if key not in pairs or contact.dist < pairs[key][0]:
                    pairs[key] = (float(contact.dist), contact.pos.copy(), contact.frame[:3].copy())
        distances = [item[0] for item in pairs.values()]
        if dofs is None:
            return min(distances, default=clearance)
        mujoco.mj_comPos(query, data)
        rows = []
        for (a, b), (_distance, point, normal) in pairs.items():
            mujoco.mj_jac(query, data, jac_a, None, point, a)
            mujoco.mj_jac(query, data, jac_b, None, point, b)
            rows.append(normal @ (jac_b[:, dofs] - jac_a[:, dofs]))
        return np.asarray(distances), np.asarray(rows).reshape(-1, len(dofs))

    def project(guess):
        result = guess.copy()
        for i, idle in enumerate(passive):
            if not idle.any() or constraints(result[i], idle) >= clearance:
                continue
            joints = np.concatenate([arm for side, arm in enumerate(arms) if idle[side]])
            addresses = model.jnt_qposadr[joints]
            dofs = model.jnt_dofadr[joints]
            state = result[i]
            lo = np.maximum(ranges[joints, 0], qpos[i, addresses] - .55)
            hi = np.minimum(ranges[joints, 1], qpos[i, addresses] + .55)
            for _ in range(14):
                distances, rows = constraints(state, idle, dofs)
                prior = distances.min(initial=clearance)
                if prior >= clearance - .0002:
                    break
                active = (distances < clearance + .001) & (np.linalg.norm(rows, axis=1) > 1e-6)
                A, b = rows[active], clearance - .00015 - distances[active]
                if not len(A):
                    break
                current = state[addresses].copy()
                bounds = list(zip(np.maximum(lo - current, -.14), np.minimum(hi - current, .14),
                                  strict=True))
                step = minimize(
                    lambda dx: (float(dx @ dx) * .5, dx), np.zeros(len(dofs)),
                    jac=True, bounds=bounds,
                    constraints={
                        "type": "ineq",
                        "fun": lambda dx, rows=A, offsets=b: rows @ dx - offsets,
                        "jac": lambda _, rows=A: rows,
                    },
                    method="SLSQP", options={"maxiter": 16, "ftol": 1e-9},
                ).x
                if np.linalg.norm(step) < .0002:
                    break
                for scale in (1., .5, .25):
                    state[addresses] = np.clip(current + scale * step, lo, hi)
                    if constraints(state, idle) > prior + 1e-5:
                        break
                else:
                    state[addresses] = current
                    break
        return result

    initial = [constraints(q, idle) for q, idle in zip(qpos, passive, strict=True)]
    final = qpos
    if min(initial) < clearance:
        separated = project(qpos)
        smoothed = qpos.copy()
        for side, joints in enumerate(arms):
            adr = model.jnt_qposadr[joints]
            correction = smooth_columns(separated[:, adr] - qpos[:, adr], times,
                                        acceleration_weight=.00025)
            idle = passive[:, side]
            block = np.ix_(idle, adr)
            smoothed[block] = np.clip(smoothed[block] + correction[idle], *ranges[joints].T)
        final = project(smoothed)
    after = [constraints(q, idle) for q, idle in zip(final, passive, strict=True)]
    midpoint_depth = []
    velocity = np.empty(model.nv)
    midpoint = np.empty(model.nq)
    for i in range(len(times) - 1):
        mujoco.mj_differentiatePos(query, velocity, 1., final[i], final[i + 1])
        midpoint[:] = final[i]
        mujoco.mj_integratePos(query, midpoint, velocity, .5)
        midpoint_depth.append(constraints(midpoint, passive[i] & passive[i + 1]))
    return final, {
        "enabled": True, "target_clearance_m": clearance,
        "minimum_before_m": min(initial), "minimum_after_m": min(after),
        "minimum_midpoint_m": min(midpoint_depth, default=clearance),
        "remaining_frames": np.flatnonzero(np.asarray(after) < clearance - .0002).tolist(),
        "penetrating_frames": np.flatnonzero(np.asarray(after) < -.0002).tolist(),
        "penetrating_midpoints": np.flatnonzero(np.asarray(midpoint_depth) < -.0002).tolist(),
    }
