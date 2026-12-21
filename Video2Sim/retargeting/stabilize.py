"""Sequential whole-body support fitting for synchronized interaction references."""

import mujoco as mj
import numpy as np
import scipy.sparse as sp
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .balance import audit, balance_trace, sole_ids


def seat_mechanism(model, q, events):
    """Take up the last fraction of travel only on a nearly fully pressed linked hinge."""
    q = q.copy()
    for e in events:
        if e.get("kind") != "press":
            continue
        j = model.body_jntadr[e["target_body"]]
        if j < 0 or not model.jnt_limited[j] or model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
            continue
        a = model.jnt_qposadr[j]
        x = q[:, a]
        hi = model.jnt_range[j, 1]
        peak = x[e["start_frame"] : e["end_frame"]].max()
        if not 0 < hi - peak < 0.01 or peak - x[0] < 0.1:
            continue
        for h in range(model.neq):
            if (
                model.eq_type[h] != mj.mjtEq.mjEQ_JOINT
                or model.eq_obj2id[h] != j
                or not model.eq_active0[h]
                or np.any(model.eq_data[h, 2:5])
            ):
                continue
            lid = model.eq_obj1id[h]
            if lid < 0:
                continue
            delta = (hi - peak) * np.clip((x - x[0]) / (peak - x[0]), 0, 1)
            new = q[:, model.jnt_qposadr[lid]] + delta * model.eq_data[h, 1]
            if model.jnt_limited[lid] and (
                new.max() > model.jnt_range[lid, 1] or new.min() < model.jnt_range[lid, 0]
            ):
                continue
            q[:, model.jnt_qposadr[lid]] = new
            x += delta
            break
    return q


def targets(model, q, t, events):
    n = len(q)
    _, _, _, feet, _, _, extra = balance_trace(model, q, t, events)
    masks = {}
    for e in events:
        if e["effector"].endswith("_hand"):
            b = model.body(e["effector"].replace("_hand", "_o6_hand_base_link")).id
            masks.setdefault(b, np.zeros(n, bool))[e["start_frame"] : e["end_frame"]] = True
    d = mj.MjData(model)
    hands = {}
    lower = {}
    floor = int(np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)[0])
    knees = [
        g
        for g, b in enumerate(model.geom_bodyid)
        if model.body(b).name.endswith("_knee_link") and model.geom_contype[g]
    ]
    for i, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_fwdPosition(model, d)
        for g in knees:
            dist = mj.mj_geomDistance(model, d, floor, g, 0.04, None)
            if dist < 0.025:
                lower[i, g] = -0.0008 if dist < 0.005 else dist

        for b, mask in masks.items():
            near = mask[i] or (not mask[0] and np.any(mask[max(0, i - 70) : i + 71]))
            if near:
                hands[i, b] = (
                    d.xpos[b].copy(),
                    d.xmat[b].reshape(3, 3).copy(),
                    1.0 if mask[i] else 0.15,
                )
    # Fit the toe pair of the folded leg and level nearly flat bearing soles.
    floor_z = model.geom_pos[floor, 2]
    height = feet[:, :, :, 2]
    bearing = height.min(axis=2) < 0.003
    flat = bearing & (height.max(axis=2) < 0.023)
    toe = (height.min(axis=2) < 0.023) & (height.max(axis=2) > 0.065)
    ground = flat[:, :, None] | (toe[:, :, None] & (height < 0.028)) | (abs(height) < 0.003)
    # Monocular mapping can leave both soles slightly above the plane.
    # Only infer support inside a visually supported stance and cap vertical
    # correction. Never convert an object press or a moving swing into stance.
    for e in events:
        if (
            e.get("source") != "director_estimate_not_measured_contact"
            or e["target_body"] != 0
            or e.get("kind") != "support"
            or e.get("effector") not in ("left_foot", "right_foot")
        ):
            continue
        leg = int(e["effector"] == "right_foot")
        ticks = np.arange(n)
        active = (ticks >= e["start_frame"]) & (ticks < e["end_frame"])
        for other in events:
            if other["effector"] == e["effector"] and other["target_body"] != 0:
                active[other["start_frame"] : other["end_frame"]] = False
        xy = feet[:, leg, :, :2].mean(1)
        speed = np.linalg.norm(np.gradient(xy, t, axis=0), axis=1)
        planted = (
            active
            & (speed < 0.25)
            & (height[:, leg].max(1) < 0.045)
            & (height[:, leg].min(1) > -0.01)
        )
        ground[planted, leg] = True
    if any(e.get("kind") == "push" for e in events):
        # Extend double support by shortening low-clearance swing boundaries.
        for leg in range(2):
            level = np.flatnonzero(height[:, leg].max(axis=1) < 0.0008)
            if not len(level):
                continue
            for frame in np.flatnonzero(height[:, leg].max(axis=1) < 0.016):
                anchor = level[np.argmin(abs(level - frame))]
                if abs(anchor - frame) <= 4:
                    feet[frame, leg] = feet[anchor, leg]
                    ground[frame, leg] = True
        # Contract wide walking stances laterally without moving a planted foot.
        axis = feet[0, 0, :, :2].mean(0) - feet[0, 1, :, :2].mean(0)
        if np.linalg.norm(axis) < 0.01:
            raise ValueError("Cannot determine stance axis")
        axis = axis / np.linalg.norm(axis)
        width = (feet[:, 0, :, :2] - feet[:, 1, :, :2]).mean(axis=1) @ axis
        delta = np.clip((width.min() - 0.145) * 0.5, 0, 0.034)
        feet[:, 0, :, :2] -= delta * axis
        feet[:, 1, :, :2] += delta * axis
    anchor = feet.copy()
    anchor[:, :, :, 2] += floor_z
    # Keep anchored XY when a foot is already planted.
    hulls = []
    for i, points in enumerate(feet):
        hulls.append(
            np.vstack(
                (
                    points[ground[i], :2],
                    np.asarray(extra[i] if not any(j == i for j, g in lower) else []).reshape(
                        -1, 2
                    ),
                )
            )
        )
    return anchor, ground, hulls, hands, lower, floor


def boundaries(points):
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return None
    hull = ConvexHull(points)
    edges = hull.equations
    return edges[:, :2], -edges[:, 2] - 0.10 * (
        -edges[:, 2] - edges[:, :2] @ points[hull.vertices].mean(0)
    )


def linearize(model, q, t, events, goals, cols):
    n = len(q)
    anchor, ground, hulls, hands, lower, floor = goals
    com, zmp, cp, _, forces, _, _ = balance_trace(model, q, t, events)
    d = mj.MjData(model)
    robot = model.body("pelvis").id
    mass = model.body_subtreemass[robot]
    jac = np.zeros((3, model.nv))
    rot = np.zeros_like(jac)
    soles = sole_ids(model)
    pose_blocks = []
    residuals = []
    centroid = []
    moment = []
    for i, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_fwdPosition(model, d)
        mj.mj_jacSubtreeCom(model, d, jac, robot)
        J = jac[:, cols].copy()
        centroid.append(J)
        mj.mj_angmomMat(model, d, rot, robot)
        A = rot[:, cols] / mass
        moment.append(
            np.vstack((-A[1], A[0]))
            - (com[i, 2] - model.geom_pos[floor, 2]) * J[:2]
            + np.outer(com[i, :2] - zmp[i], J[2])
        )
        blocks = []
        errors = []
        for side, ids in enumerate(soles):
            for j, g in enumerate(ids):
                mj.mj_jacGeom(model, d, jac, None, g)
                p = d.geom_xpos[g].copy()
                p[2] -= model.geom_size[g, 0]
                aim = anchor[i, side, j].copy()
                planted = ground[i, side, j]
                if planted:
                    aim[2] = model.geom_pos[floor, 2] + 0.0001
                weight = np.array([1400, 1400, 3500]) if planted else np.array([500, 500, 700])
                blocks.append(weight[:, None] * jac[:, cols])
                errors.append((aim - p) * weight)
        for b in {b for frame, b in hands if i == frame}:
            goal, R, w = hands[i, b]
            mj.mj_jacBody(model, d, jac, rot, b)
            blocks.extend([jac[:, cols] * 8000 * w, rot[:, cols] * 1200 * w])
            errors.extend(
                [
                    (goal - d.xpos[b]) * 8000 * w,
                    Rotation.from_matrix(R @ d.xmat[b].reshape(3, 3).T).as_rotvec() * 1200 * w,
                ]
            )
        for g in (g for j, g in lower if j == i):
            points = np.empty(6)
            gap = mj.mj_geomDistance(model, d, floor, g, 0.12, points)
            mj.mj_jac(model, d, jac, None, points[3:], model.geom_bodyid[g])
            blocks.append(jac[2:3, cols] * 6000)
            errors.append([(lower[i, g] - gap) * 6000])
        for c in d.contact:
            if c.dist > -0.005:
                continue
            ba, bb = model.geom_bodyid[c.geom]
            mj.mj_jac(model, d, jac, None, c.pos, ba)
            mj.mj_jac(model, d, rot, None, c.pos, bb)
            blocks.append((c.frame[:3] @ (rot - jac)[:, cols])[None, :] * 2400)
            errors.append([(-0.004 - c.dist) * 2400])
        pose_blocks.append(np.vstack(blocks))
        residuals.append(np.concatenate(errors))
    dt = t[1] - t[0]
    second = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csr")
    D = sp.vstack([second[0], second, second[-1]]) / dt**2
    first = sp.csr_matrix(np.gradient(np.eye(n), dt, axis=0))
    C = sp.block_diag([j[:2] for j in centroid], format="csr")
    # Linearized moment balance. Root wrench and contact geometry are
    # recomputed nonlinearly after each solve.
    P = C + sp.diags(np.repeat(mass / np.maximum(forces[:, 2], 0.4 * mass * 9.81), 2)) @ sp.kron(
        D, sp.eye(2)
    ) @ sp.block_diag(moment, format="csr")
    H = (
        C
        + sp.diags(
            np.repeat(
                np.sqrt((com[:, 2] - model.geom_pos[floor, 2]) / abs(model.opt.gravity[2])), 2
            )
        )
        @ sp.kron(first, sp.eye(2))
        @ C
    )
    inequalities = []
    rhs = []
    slack = []
    for idx, (maps, values) in enumerate(((P, zmp), (H, cp), (C, com[:, :2]))):
        normals = []
        b = []
        for i, hull in enumerate(hulls):
            if idx == 1:
                hull = np.vstack(hulls[i : np.searchsorted(t, t[i] + 0.55, side="right")])
            poly = boundaries(hull)
            if poly is None or (idx == 2 and not np.all(ground[i].sum(axis=1) >= 3)):
                normals.append(np.empty((0, 2)))
                continue
            w, limit = poly
            normals.append(w)
            b.extend(limit - w @ values[i])
            slack.extend([idx * n + i] * len(w))
        inequalities.append(sp.block_diag(normals, format="csr") @ maps)
        rhs.extend(b)
    sm = sp.csr_matrix((-np.ones(len(rhs)), (np.arange(len(rhs)), slack)), shape=(len(rhs), 3 * n))
    return (
        sp.block_diag(pose_blocks, format="csr"),
        np.concatenate(residuals),
        sp.hstack((sp.vstack(inequalities), sm)),
        np.array(rhs),
    )


def step(model, q, ref, t, events, goals, idx, cols, limits, recovery=None):
    import clarabel

    n = len(q)
    width = len(idx)
    dt = t[1] - t[0]
    anchors, errors, support, rhs = linearize(model, q, t, events, goals, cols)
    x = q[:, idx].ravel()
    raw = ref[:, idx].ravel()
    scale = np.r_[[4.0, 4.0, 7.0], np.ones(width - 3)]
    first = sp.kron(sp.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n)), sp.diags(scale))
    second = sp.kron(sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)), sp.diags(scale))
    regular = sp.diags(np.tile(scale, n))
    A = sp.vstack((anchors, regular * 6, first * 38, second * 160, regular * 3), format="csr")
    b = np.r_[
        errors, 6 * regular @ (raw - x), 38 * first @ (raw - x), -160 * second @ x, np.zeros(len(x))
    ]
    cost = sp.block_diag(
        (
            A.T @ A,
            sp.diags(
                np.repeat(
                    [
                        2300.0 if any(e.get("kind") == "push" for e in events) else 1000.0,
                        600.0,
                        500.0,
                    ],
                    n,
                )
                ** 2
            ),
        ),
        format="csc",
    )
    grad = np.r_[-A.T @ b, np.zeros(3 * n)]
    lim = np.tile(limits, (n, 1))
    step_cap = np.tile(np.r_[[0.055, 0.055, 0.035], np.full(width - 3, 0.135)], n)
    acc = np.tile(np.r_[np.full(3, 17.0), np.full(width - 3, 34.98)], n - 2) * dt**2
    bound = sp.vstack((sp.eye(len(x)), second))
    bounds = sp.hstack((bound, sp.csr_matrix((bound.shape[0], 3 * n))))
    high = np.r_[np.minimum(lim[:, 1] - x, step_cap), acc - second @ x]
    low = np.r_[np.maximum(lim[:, 0] - x, -step_cap), -acc - second @ x]
    B = sp.vstack((support, bounds, -bounds), format="csc")
    y = np.r_[rhs, high, -low]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.direct_solve_method = "qdldl"
    settings.tol_gap_rel = 1e-5
    settings.tol_feas = 1e-7
    result = clarabel.DefaultSolver(
        sp.triu(cost, format="csc"), grad, B, y, [clarabel.NonnegativeConeT(len(y))], settings
    ).solve()
    if str(result.status) == "PrimalInfeasible" and recovery is not None:
        # A large second difference can exceed one local update. Compute a
        # feasible direction with a wider trust region, then cap the actual
        # update and relinearize. Physical limits remain unchanged.
        for factor in (2, 4):
            high[: len(x)] = np.minimum(lim[:, 1] - x, step_cap * factor)
            low[: len(x)] = np.maximum(lim[:, 0] - x, -step_cap * factor)
            result = clarabel.DefaultSolver(
                sp.triu(cost, format="csc"),
                grad,
                B,
                np.r_[rhs, high, -low],
                [clarabel.NonnegativeConeT(len(y))],
                settings,
            ).solve()
            if str(result.status) in ("Solved", "AlmostSolved"):
                direction = np.asarray(result.x[: len(x)])
                fraction = 1 / max(1.0, float(np.max(np.abs(direction) / step_cap)))
                recovery.append({"trust_radius_factor": factor, "applied_fraction": fraction})
                return (direction * fraction).reshape(n, width)
            if str(result.status) != "PrimalInfeasible":
                break
    if str(result.status) not in ("Solved", "AlmostSolved"):
        raise ValueError(str(result.status))
    return np.asarray(result.x[: len(x)]).reshape(n, width)


def stabilize(model, source, t, events, *, iterations=10, recovery=None):
    """Yield candidate poses without mutating the caller's source or scene."""
    if len(t) < 4 or not np.allclose(np.diff(t), t[1] - t[0], rtol=1e-5, atol=1e-8) or t[1] <= t[0]:
        raise ValueError("Support fitting needs at least four uniform timestamps")
    if (
        model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        or model.jnt_bodyid[0] != model.body("pelvis").id
    ):
        raise ValueError("Expected a floating G1 pelvis first")
    base = model.body("pelvis").id
    joints = [
        j
        for j in range(model.njnt)
        if model.body_rootid[model.jnt_bodyid[j]] == base
        and model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
        and "_o6_" not in model.joint(j).name
    ]
    idx = np.r_[:3, model.jnt_qposadr[joints]]
    cols = np.r_[:3, model.jnt_dofadr[joints]]
    limits = np.vstack((np.tile([-np.inf, np.inf], (3, 1)), model.jnt_range[joints]))
    q = seat_mechanism(model, source, events)
    goals = targets(model, q, t, events)
    for i in range(iterations):
        try:
            change = step(model, q, source, t, events, goals, idx, cols, limits, recovery)
        except ValueError as exc:
            if recovery is None or str(exc) != "PrimalInfeasible":
                raise
            recovery.append({"iteration": i + 1, "status": "unresolved_primal_infeasibility"})
            return
        q[:, idx] += change * (
            1 if i < 3 or any(e.get("kind") == "press" for e in events) else 0.65
        )
        yield q.copy()


def fit_supported(model, source, times, events, *, iterations=10):
    """Fail closed on unresolved support. Preserve O6 and the entire contact clock."""
    from .human_prior import ANCHORS, measure, metrics
    from .temporal import motion_metrics

    original = audit(model, source, times, events)
    report = {"before": original, "passed": original["passed"], "applied": False, "attempts": []}
    if original["passed"]:
        return source, report
    hand = [model.jnt_qposadr[j] for j in range(model.njnt) if "_o6_" in model.joint(j).name]
    directions, anchors, _ = measure(model, source)
    d = mj.MjData(model)
    chosen = source
    first_pass = None
    report["recovery"] = []
    sequence = stabilize(
        model, source, times, events, iterations=iterations, recovery=report["recovery"]
    )
    for i, candidate in enumerate(sequence):
        evidence = audit(model, candidate, times, events)
        trial = {"iteration": i + 1, "support": evidence}
        report["attempts"].append(trial)
        if evidence["passed"]:
            new_dirs, new_anchors, _ = measure(model, candidate)
            error = metrics(new_dirs, directions, 1.0 / np.median(np.diff(times)))["mean_deg"]
            hand_error = 0.0
            for e in events:
                if e["effector"] in ("left_hand", "right_hand"):
                    frames = slice(e["start_frame"], e["end_frame"])
                    j = ANCHORS.index(e["effector"].replace("_hand", "_o6_hand_base_link"))
                    hand_error = max(
                        hand_error,
                        float(
                            np.max(
                                np.linalg.norm(new_anchors[frames, j] - anchors[frames, j], axis=1)
                            )
                        ),
                    )
            depth = 0.0
            for pose in candidate:
                d.qpos[:] = pose
                mj.mj_fwdPosition(model, d)
                depth = max(depth, max((-c.dist for c in d.contact), default=0.0))
            motion = motion_metrics(model, candidate, times)
            delta = float(np.max(np.linalg.norm(candidate[:, :3] - source[:, :3], axis=1)))
            trial.update(
                mean_direction_change_deg=error,
                peak_overlap_m=depth,
                peak_palm_change_m=hand_error,
                peak_pelvis_change_m=delta,
                motion=motion,
            )
            root_acc = np.abs(np.diff(candidate[:, :3], n=2, axis=0)) / (times[1] - times[0]) ** 2
            root_feasible = bool(np.all(root_acc * [4, 4, 7] <= 17.001))
            trial["root_acceleration_passed"] = root_feasible
            if (
                root_feasible
                and error <= 5
                and delta <= 0.15
                and hand_error <= 0.003
                and depth < 0.010
                and motion["body_max_acceleration_rad_s2"] <= 35
                and motion.get("hand_max_acceleration_rad_s2", 0) <= 60
                and np.array_equal(source[:, hand], candidate[:, hand])
            ):
                if first_pass is None:
                    first_pass = i
                chosen = candidate
                report.update(applied=True, passed=True, selected_iteration=i + 1, after=evidence)
        if first_pass is not None and i >= first_pass + 3:
            break
    return chosen, report
