"""Bounded whole-clip G1 refinement in the pelvis frame, independent of task and scene."""

import numpy as np
from scipy import sparse
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

# SMPL-X index -> anatomical robot landmark. End effectors are constrained separately.
LANDMARKS = {0: "pelvis", 12: "torso_link"}
EDGES = [(0, 12)]
ANCHORS = []
for side, offset in (("left", 0), ("right", 1)):
    for index, link in (
        (1, "hip_roll"),
        (4, "knee"),
        (7, "ankle_roll"),
        (16, "shoulder_roll"),
        (18, "elbow"),
        (20, "wrist_yaw"),
    ):
        LANDMARKS[index + offset] = f"{side}_{link}_link"
    EDGES.extend((a + offset, b + offset) for a, b in ((1, 4), (4, 7), (16, 18), (18, 20)))
    ANCHORS.extend([f"{side}_ankle_roll_link", f"{side}_o6_hand_base_link"])
START, END = np.array(EDGES).T


def human_skeleton(source, template):
    """Reconstruct body joints with shape, removing translation and global rotation."""
    with np.load(source, allow_pickle=False) as motion:
        pose = motion["poses"][:, 3:66].reshape(-1, 21, 3)
        beta = motion["betas"].reshape(-1)
    with np.load(template, allow_pickle=True, encoding="latin1") as body:
        vertices = body["v_template"] + body["shapedirs"][:, :, : len(beta)] @ beta
        rest = body["J_regressor"][:22] @ vertices
        parents = body["kintree_table"][0, :22].astype(int)
    xyz = np.zeros((len(pose), 22, 3))
    rotations = [Rotation.from_quat([0.5, 0.5, 0.5, 0.5])]
    for i in range(1, 22):
        parent = parents[i]
        xyz[:, i] = xyz[:, parent] + rotations[parent].apply(rest[i] - rest[parent])
        rotations.append(rotations[parent] * Rotation.from_rotvec(pose[:, i - 1]))
    return xyz


def directions(xyz):
    bones = xyz[..., END, :] - xyz[..., START, :]
    length = np.linalg.norm(bones, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-6):
        raise ValueError("Invalid source or robot bone")
    return bones / length


def metrics(robot, target, fps):
    if robot.shape != target.shape or len(robot) < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid motion timeline")
    angle = np.degrees(np.arccos(np.clip((robot * target).sum(-1), -1, 1)))
    velocity = np.diff(robot - target, axis=0) * fps
    return {
        "mean_deg": float(angle.mean()),
        "p90_deg": float(np.percentile(angle, 90)),
        "velocity_rms": float(np.sqrt(np.mean(velocity**2))) if velocity.size else None,
    }


def measure(model, poses):
    import mujoco

    data = mujoco.MjData(model)
    points = np.zeros((len(poses), 22, 3))
    ids = [model.body(name).id for name in LANDMARKS.values()]
    anchors = [model.body(name).id for name in ANCHORS]
    positions = []
    rotations = []
    for i, q in enumerate(poses):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        points[i, list(LANDMARKS)] = data.xpos[ids] @ data.xmat[ids[0]].reshape(3, 3)
        positions.append(data.xpos[anchors])
        rotations.append(data.xmat[anchors])
    return directions(points), np.array(positions), np.array(rotations)


def linearize(model, q, columns):
    """Body direction Jacobians and palm/ankle twist Jacobians per frame."""
    import mujoco

    data = mujoco.MjData(model)
    ids = {i: model.body(name).id for i, name in LANDMARKS.items()}
    anchors = [model.body(name).id for name in ANCHORS]
    pos, rot = np.empty((2, 3, model.nv))
    blocks = []
    locks = []
    for pose in q:
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        jac = {}
        for body in set(ids.values()) | set(anchors):
            mujoco.mj_jacBody(model, data, pos, rot, body)
            jac[body] = (pos[:, columns], rot[:, columns])
        rows = []
        for i, j in EDGES:
            a, b = ids[i], ids[j]
            v = data.xpos[b] - data.xpos[a]
            length = np.linalg.norm(v)
            projection = np.eye(3) - np.outer(v, v) / length**2
            rows.append(
                data.xmat[ids[0]].reshape(3, 3).T @ projection @ (jac[b][0] - jac[a][0]) / length
            )
        blocks.append(np.vstack(rows))
        locks.append(
            np.vstack([block for b in anchors for block in (300 * jac[b][0], 30 * jac[b][1])])
        )
    return sparse.block_diag(blocks, format="csr"), sparse.block_diag(locks, format="csr")


def refine(model, q, human, fps, *, replay=None):
    """One sparse Gauss-Newton step, followed by exact FK acceptance or rollback."""
    if len(q) < 3 or q.shape != (len(human), model.nq) or not np.isfinite(q).all():
        raise ValueError("Invalid UMR trajectory")
    target = directions(human)
    robot, xyz, rot = measure(model, q)
    before = metrics(robot, target, fps)
    joints = np.array(
        [
            j
            for j in range(model.njnt)
            if model.joint(j).name.endswith("_joint")
            and "_o6_" not in model.joint(j).name
            and model.jnt_limited[j]
        ]
    )
    if len(joints) != 29:
        raise ValueError("Expected a G1 body with 29 limited joints")
    addr = model.jnt_qposadr[joints]
    jac, lock = linearize(model, q, model.jnt_dofadr[joints])
    identity = sparse.eye(len(q), format="csr")
    diff = identity[1:] - identity[:-1]
    accel = diff[1:] - diff[:-1]
    rate = sparse.kron(diff, sparse.eye(3 * len(EDGES))) * (0.06 * fps)
    smooth = sparse.kron(accel, sparse.eye(len(joints))) * (0.07 * fps) ** 2
    error = (target - robot).ravel()
    system = sparse.vstack([jac, rate @ jac, lock, smooth], format="csr")
    rhs = np.r_[error, rate @ error, np.zeros(lock.shape[0] + smooth.shape[0])]
    # Freeze saturated joints and redistribute their residual along the chain.
    normal = (system.T @ system + 0.25 * sparse.eye(jac.shape[1])).tocsc()
    gradient = system.T @ rhs
    lo, hi = model.jnt_range[joints].T
    low = (lo - q[:, addr]).ravel()
    high = (hi - q[:, addr]).ravel()
    free = np.ones(len(low), bool)
    delta = np.zeros(len(low))
    for _ in range(6):
        if not free.any():
            break
        lower_matrix = sparse.tril(normal[free][:, free], format="coo")
        diagonal = lower_matrix.row - lower_matrix.col
        bands = np.zeros((1 + diagonal.max(), free.sum()))
        bands[diagonal, lower_matrix.col] = lower_matrix.data
        delta[free] = solveh_banded(
            bands, (gradient - normal @ np.where(free, 0, delta))[free], lower=True
        )
        violations = (delta < low) | (delta > high)
        if not violations.any():
            break
        delta = np.clip(delta, low, high)
        free[violations] = False
    delta = delta.reshape(len(q), -1)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite trajectory update")
    lower, upper = model.jnt_range[joints].T
    scale = min(1.0, np.deg2rad(6) / max(1e-9, abs(delta).max()))
    report = {
        "stage": "kinematic_only",
        "before": before,
        "after": before,
        "applied": False,
        "trials": [],
    }
    baseline = None
    if replay is not None:
        report["stage"] = "paired_body_replay"
    for step in scale * np.array([1, 0.5, 0.25, 0.125, 0.0625]):
        trial = q.copy()
        trial[:, addr] = np.clip(q[:, addr] + step * delta, lower, upper)
        actual, p, r = measure(model, trial)
        after = metrics(actual, target, fps)
        offset = np.linalg.norm(p - xyz, axis=-1)
        angle = np.degrees(np.arccos(np.clip(((rot * r).sum(-1) - 1) / 2, -1, 1)))
        checks = {
            "direction": after["mean_deg"] < before["mean_deg"] - 1e-5,
            "tail": after["p90_deg"] <= before["p90_deg"] + 0.1,
            "timing": after["velocity_rms"] <= before["velocity_rms"] * 1.01 + 1e-7,
            "position": offset.max() <= 0.002,
            "orientation": angle.max() <= 1,
            "bounded": abs(trial[:, addr] - q[:, addr]).max() <= np.deg2rad(6) + 1e-7,
        }
        report["trials"].append(
            {
                "metrics": after,
                "anchor_mm": float(offset.max() * 1000),
                "anchor_deg": float(angle.max()),
                "checks": {k: bool(v) for k, v in checks.items()},
            }
        )
        if all(checks.values()):
            if replay is not None:
                if baseline is None:
                    baseline = replay(q)
                paired = compare_replays(model, human, fps, baseline, replay(trial))
                report["trials"][-1]["motor"] = paired
                if not paired["passed"]:
                    continue
            report.update(after=after, applied=True)
            return trial, report
    return q.copy(), report


def tracking_metrics(model, states, human, fps):
    robot, _, _ = measure(model, states)
    return metrics(robot, directions(human), fps)


def tracking_cost(report):
    """Secondary preference within the same balance and contact coverage tier."""
    return report["mean_deg"] + 0.25 * report["p90_deg"] + 5 * (report["velocity_rms"] or 0)


def compare_replays(model, human, fps, baseline, candidate):
    """Compare two executed traces aligned at source timestamps. Never infer task success."""
    if len(candidate) != len(human) or len(baseline) != len(human):
        return {"passed": False, "reason": "incomplete_replay"}
    old = tracking_metrics(model, baseline, human, fps)
    new = tracking_metrics(model, candidate, human, fps)
    checks = {
        "mean_direction": new["mean_deg"] < old["mean_deg"],
        "tail_direction": new["p90_deg"] <= old["p90_deg"] + 0.1,
        "velocity": len(human) >= 3 and new["velocity_rms"] <= old["velocity_rms"] * 1.01 + 1e-7,
    }
    return {
        "scope": "body_similarity_only",
        "baseline": old,
        "candidate": new,
        "checks": checks,
        "passed": all(checks.values()),
    }
