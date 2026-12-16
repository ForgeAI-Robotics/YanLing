"""Transfer one free-object grasp while preserving finger and support trajectories."""

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.retargeting.contacts import EFFECTORS

from .setup import smooth


def transfer(model, qpos, times, events, offset):
    """Move a pickup locally and blend back before an existing release."""
    import mujoco

    holds = [
        e
        for e in events
        if e["effector"].endswith("_hand")
        and e.get("kind", "grasp") in ("grasp", "carry")
        and e["target_body"]
    ]
    if len(holds) != 1:
        return qpos, None
    event = holds[0]
    root = model.body_weldid[event["target_body"]]
    joint = model.body_jntadr[root]
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        return qpos, None
    if any(e is not event and model.body_rootid[e["target_body"]] == root for e in events):
        return qpos, None
    start, stop = event["start_frame"], event["end_frame"]
    opening = event.get("opening_frame", stop)
    if not 0 <= start < opening <= stop <= len(times):
        raise ValueError("Invalid grasp interval")
    # Keep an offset through acquisition, then recover the original release pose.
    weight = np.ones(len(times))
    if opening < len(times):
        end = times[opening]
        begin = (times[start] + end) / 2
        if end - begin < 0.15:
            return qpos, None
        weight -= smooth(np.clip((times - begin) / (end - begin), 0, 1))
    reach = smooth(np.clip(1 + (times - times[start]) / 0.35, 0, 1))
    shift = np.r_[offset, 0.0]
    result = qpos.copy()
    adr = model.jnt_qposadr[joint]
    result[:, adr : adr + 3] += weight[:, None] * shift
    hand = event["effector"]
    side = hand.split("_")[0]
    palm = model.body(EFFECTORS[hand][0]).id
    arm = [
        j
        for j in range(model.njnt)
        if model.joint(j).name.startswith((side + "_shoulder_", side + "_elbow_", side + "_wrist_"))
        and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    if not arm:
        raise ValueError("No arm chain for grasp transfer")
    idx, dofs = model.jnt_qposadr[arm], model.jnt_dofadr[arm]
    lo, hi = model.jnt_range[arm].T
    data = mujoco.MjData(model)
    jp, jr = np.empty((2, 3, model.nv))
    peak_pos = peak_rot = 0.0
    for t in np.flatnonzero(weight * reach):
        data.qpos[:] = qpos[t]
        mujoco.mj_fwdPosition(model, data)
        target = data.xpos[palm] + shift * weight[t] * reach[t]
        orientation = data.xmat[palm].reshape(3, 3).copy()
        for _ in range(16):
            dp = target - data.xpos[palm]
            dr = Rotation.from_matrix(orientation @ data.xmat[palm].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(dp) < 0.0001 and np.linalg.norm(dr) < 0.001:
                break
            mujoco.mj_jacBody(model, data, jp, jr, palm)
            jac = np.vstack((jp[:, dofs], 0.12 * jr[:, dofs]))
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), np.r_[dp, 0.12 * dr])
            data.qpos[idx] = np.clip(data.qpos[idx] + np.clip(step, -0.06, 0.06), lo, hi)
            mujoco.mj_fwdPosition(model, data)
        peak_pos = max(peak_pos, float(np.linalg.norm(target - data.xpos[palm])))
        peak_rot = max(
            peak_rot,
            float(Rotation.from_matrix(orientation @ data.xmat[palm].reshape(3, 3).T).magnitude()),
        )
        result[t, idx] = data.qpos[idx]
    if peak_pos > 0.002 or peak_rot > 0.02:
        raise ValueError(f"Unreachable grasp offset: {peak_pos:.5f} m, {peak_rot:.5f} rad")
    return result, {
        "effector": hand,
        "target_body": int(event["target_body"]),
        "peak_position_error_m": peak_pos,
        "peak_orientation_error_rad": peak_rot,
        "offset_m": shift.tolist(),
    }


def release_checks(model, states, times, events):
    """Check explicit opening events even when there is no containment goal."""
    import mujoco

    checks = []
    data = mujoco.MjData(model)
    for event in events:
        if "opening_frame" not in event or not event["effector"].endswith("_hand"):
            continue
        opening = event["opening_frame"]
        if not 0 <= opening < len(times):
            raise ValueError("Opening frame outside the replay clock")
        stop = min(event["end_frame"], len(times) - 1)
        side = event["effector"].split("_")[0] + "_o6_"
        obj = model.body_weldid[event["target_body"]]
        begin = max(event["start_frame"], np.searchsorted(times, times[opening] - 0.05) - 1)
        end = np.searchsorted(times, times[stop] + 0.15, side="right")
        history = []
        for frame in range(begin, end):
            data.qpos[:] = states[frame]
            mujoco.mj_fwdPosition(model, data)
            history.append(
                any(
                    c.efc_address >= 0
                    and obj in model.body_weldid[model.geom_bodyid[c.geom]]
                    and any(model.body(b).name.startswith(side) for b in model.geom_bodyid[c.geom])
                    for c in data.contact[: data.ncon]
                )
            )
        detached = next(
            (
                int(begin + i)
                for i in range(1, len(history) - 1)
                if history[i - 1] and not any(history[i : i + 2])
            ),
            None,
        )
        checks.append(
            {
                "effector": event["effector"],
                "opening_frame": opening,
                "detachment_frame": detached,
                "passed": detached is not None,
            }
        )
    return checks
