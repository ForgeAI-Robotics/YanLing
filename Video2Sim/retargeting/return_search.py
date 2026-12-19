"""Local refinement of an already reviewed tabletop target and contact windows."""

from pathlib import Path

import numpy as np

from ..contracts import write_json
from .grasp_search import _screen
from .mesh_grasp import _couple, _motors, _ramp


def _arm_response(model, q, side):
    """Map a small vertical wrist displacement to the active arm using damped IK."""
    import mujoco as mj

    palm = model.body(side + "_o6_hand_base_link").id
    joints = [
        i
        for i in range(model.njnt)
        if model.joint(i).name.startswith((side + "_shoulder_", side + "_elbow_", side + "_wrist_"))
    ]
    dofs = model.jnt_dofadr[joints]
    data = mj.MjData(model)
    jac = np.zeros((6, model.nv))
    heights, response = [], []
    for row in q:
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_jacBody(model, data, jac[:3], jac[3:], palm)
        heights.append(data.xpos[palm, 2])
        mat = jac[:, dofs].copy()
        mat[3:] *= 0.2
        response.append(mat.T @ np.linalg.inv(mat @ mat.T + 0.00008 * np.eye(6)))
    return joints, np.array(heights), np.array(response)[:, :, 2]


def _phases(times, heights, events, records, advance, reduction):
    """Keep each contact interval fixed. Leave earlier successful lifts alone."""
    pressure = np.zeros(len(times))
    displacement = np.zeros(len(times))
    by_id = {r["event_id"]: r for r in records}
    if len(by_id) != len(records) or set(by_id) != {e["event_id"] for e in events}:
        raise ValueError("Replay does not match the requested lift events")
    for event in events:
        if by_id[event["event_id"]]["passed"]:
            continue
        first, last = event["start_frame"], event["end_frame"] - 1
        if not 0 <= first < last < len(times):
            raise ValueError("Invalid lift window")
        phase = (times - times[first]) / (times[last] - times[first])
        pressure += _ramp((phase - 0.23) / 0.24) * _ramp((0.84 - phase) / 0.20)
        window = slice(first, last + 1)
        rise = np.maximum(0, heights[window] - heights[first])
        displacement[window] -= rise * reduction
        if advance:
            u = np.linspace(0, 1, len(rise))
            moved = np.interp(np.clip(u + advance * np.minimum(1.0, u * 3.0), 0.0, 1.0), u, rise)
            displacement[window] += (moved - rise) * (1 - reduction)
    return pressure, displacement


def refine_return(model, target, times, events, scene, output):
    """Screen a reviewed seed and up to 24 small grip and wrist corrections.

    Return the first verified target or None. The nominal free pose is constant
    throughout every trial, including the returned target. Use the saved physical
    trajectory for object motion. This function does not infer contact windows.
    """
    import mujoco as mj

    lifts = [e for e in events if e["target_body"]]
    if not lifts or len({(e["target_body"], e["effector"]) for e in lifts}) != 1:
        raise ValueError("Expected one free object and one active hand")
    side = lifts[0]["effector"].split("_")[0]
    root = model.body_weldid[lifts[0]["target_body"]]
    joint = model.body_jntadr[root]
    if (
        joint < 0
        or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE
        or side not in ("left", "right")
    ):
        raise ValueError("Invalid tabletop grasp")
    a = model.jnt_qposadr[joint]
    q = np.array(target, dtype=float, copy=True)
    times = np.asarray(times, dtype=float)
    q[:, a : a + 7] = q[0, a : a + 7].copy()
    output = Path(output)
    cache, trials = {}, []

    def replay(pose, grip, advance, reduction):
        idx = len(trials)
        report, ok, peaks = _screen(scene, output / str(idx), pose, times, events, a, cache)
        trials.append(
            {
                "index": idx,
                "closure_rad": grip,
                "advance": advance,
                "reduction": reduction,
                "passed": ok,
                "peaks": peaks,
            }
        )
        write_json(output / "selection.json", {"accepted": idx if ok else None, "attempts": trials})
        return report, ok

    initial, ok = replay(q, 0.0, 0.0, 0.0)
    if ok:
        return q
    records = initial["tabletop_return"]["lifts"]
    if all(r["passed"] for r in records):
        return None
    joints, heights, response = _arm_response(model, q, side)
    arm = model.jnt_qposadr[joints]
    motors = _motors(model, side)
    columns = model.jnt_qposadr[motors]
    for advance, reduction in [(0.0, 0.0), (0.07, 0.0), (0.125, 0.13), (0.19, 0.13)]:
        pressure, dz = _phases(times, heights, lifts, records, advance, reduction)
        for magnitude in (0.008, 0.02, 0.04, 0.06, 0.08, 0.10):
            pose = q.copy()
            pose[:, arm] = np.clip(q[:, arm] + response * dz[:, None], *model.jnt_range[joints].T)
            extra = magnitude * np.array([0.0, 0.6, 1.0, 1.0, 1.0, 1.0])
            values = q[:, columns] + pressure[:, None] * extra
            _couple(model, pose, motors, np.clip(values, *model.jnt_range[motors].T))
            _, ok = replay(pose, magnitude, advance, reduction)
            if ok:
                return pose
    return None
