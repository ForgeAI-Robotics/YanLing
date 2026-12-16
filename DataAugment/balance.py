"""Correct the approach before joining an interaction."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from Video2Sim.retargeting.balance import audit, balance_trace


def correct_approach(
    model, frames, paths, phases, dt, root, payloads, events, ramp, legs, reference
):
    """Preview pressure transfer, then refit legs against the original ankles."""
    from scipy.spatial.transform import Rotation

    from Video2Sim.retargeting.support import fit_support

    n = len(frames)
    d = mj.MjData(model)
    d.qpos[:] = reference
    mj.mj_kinematics(model, d)
    tilts = []
    for k, side in enumerate(("left", "right")):
        final = d.xmat[model.body(side + "_ankle_roll_link").id].reshape(3, 3)
        yaw = Rotation.from_euler("z", paths[-1, k, 3], degrees=True)
        tilt = (yaw.inv() * Rotation.from_matrix(final)).as_rotvec()
        tilts.append(Rotation.from_rotvec((1 - ramp[:, None]) * tilt).as_matrix())
    t = np.arange(n) * dt
    target = None
    # Linearized pressure response of a moving pelvis with anchored feet.
    second = np.diff(np.eye(n), n=2, axis=0)
    response = 0.85 * np.eye(n)[1:-1] - 0.068 / dt**2 * second
    # Allow an initial stance offset while matching velocity at both ends.
    weights = np.ones(n - 2)
    weights[:] = 0.28
    weights *= 1 + 1.5 * np.exp(-np.arange(n - 2)[::-1] * dt / 0.12)
    for _, start, end in phases:
        weights[start - 1 : end] = 1.0
    matrix = weights[:, None] * response
    matrix[:, 1] += matrix[:, 0]
    matrix = matrix[:, 1:-2]
    gain = np.linalg.solve(matrix.T @ matrix + 0.003 * np.eye(n - 3), matrix.T) * weights
    for _ in range(5):
        com, zmp, _, feet, *_ = balance_trace(model, frames, t, events, approach_only=True)
        if target is None:
            centers = feet[:, :, :, :2].mean(axis=2)
            target = centers.mean(axis=1)
            cursor = 0
            for side, start, end in phases:
                center = centers[start, 1 - side]
                target[cursor : start + 1] = np.linspace(target[cursor], center, start - cursor + 1)
                target[start : end + 1] = center
                cursor = end
            target[cursor:] = np.linspace(target[cursor], com[-1, :2], n - cursor)
            target = gaussian_filter1d(target, 0.042 / dt, axis=0, mode="nearest")
        delta = gain @ (target[1:-1] - zmp[1:-1])
        shift = np.vstack((delta[0], delta, np.zeros((2, 2))))
        if np.max(abs(shift)) < 0.00015:
            break
        for adr in [root, *payloads]:
            frames[:, adr : adr + 2] += 0.89 * shift
        for k, side in enumerate(("left", "right")):
            frames = fit_support(model, frames, side, paths[:, k], tilt=tilts[k])
        frames[-1, legs] = reference[legs]
    return frames


def match_entry(model, frames, source, dt, payloads):
    """Blend the incoming generalized velocity on the robot and carried payloads."""
    length = min(len(frames), max(4, round(0.33 / dt)))
    velocity = np.empty(model.nv)
    mj.mj_differentiatePos(model, velocity, dt, source[0], source[1])
    mask = np.zeros(model.nv, dtype=bool)
    for j, b in enumerate(model.jnt_bodyid):
        if model.body_rootid[b] == model.body("pelvis").id or model.jnt_qposadr[j] in payloads:
            mask[
                model.jnt_dofadr[j] : model.jnt_dofadr[j]
                + (6 if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE else 1)
            ] = True
    velocity[~mask] = 0
    for i in range(1, length):
        mj.mj_integratePos(
            model, frames[-i], velocity, -dt * i * (1 - (i / length) ** 2) ** 3 * 0.75
        )


def screen(model, q, t, events, n):
    """Check the approach and first original frame, including the velocity transition."""
    r = audit(model, q[: n + 2], t[: n + 2], events, prefix=n + 1)
    com = balance_trace(model, q[n - 2 : n + 2], t[n - 2 : n + 2], approach_only=True)[0]
    speed = np.diff(com, axis=0) / np.diff(t[n - 2 : n + 2])[:, None]
    r["join_com_delta_v_m_s"] = float(np.max(np.linalg.norm(np.diff(speed, axis=0), axis=1)))
    r["join_root_delta_v_m_s"] = float(
        np.linalg.norm(
            (q[n, :3] - q[n - 1, :3]) / (t[n] - t[n - 1])
            - (q[n + 1, :3] - q[n, :3]) / (t[n + 1] - t[n])
        )
    )
    if not r["passed"] or r["join_com_delta_v_m_s"] > 0.08 or r["join_root_delta_v_m_s"] > 0.08:
        raise ValueError(f"Approach balance failed {r}")
    return r
