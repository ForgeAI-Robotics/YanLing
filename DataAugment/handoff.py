"""Select a supported handoff using continuous motor probes in the target frame."""

import numpy as np

from Video2Sim.simulation.g1 import JOINT_NAMES

from .setup import smooth

LIMITS = {
    "pelvis_m": 0.04,
    "heading_deg": 5.0,
    "foot_m": 0.03,
    "foot_deg": 5.0,
    "torso_deg": 4.0,
    "velocity_m_s": 0.10,
    "joints_deg": 8.0,
}


def approach_clock(times, entry, scale):
    """Change approach speed only. Ease back to the original clock before entry."""
    times = np.asarray(times, dtype=float)
    if not 0 < entry < len(times) or not 0.8 <= scale <= 1.2:
        raise ValueError("Invalid handoff clock")
    dt = np.diff(times)
    if not np.isfinite(times).all() or np.any(dt <= 0):
        raise ValueError("Expected increasing timestamps")
    if scale == 1:
        return times.copy()
    span = min(0.45, times[entry] - times[0])
    phase = np.clip((times[entry] - times[:entry]) / span, 0, 1)
    result = times.copy()
    result[1 : entry + 1] = times[0] + np.cumsum(dt[:entry] * (1 + (scale - 1) * smooth(phase)))
    result[entry + 1 :] += result[entry] - times[entry]
    return result


def window_end(times, events, prefix):
    """Keep every event and all carry/release phases on the original frame indices."""
    stop = int(np.searchsorted(times, times[prefix] + 1.2, side="right"))
    for e in events:
        if e.get("source") == "stance_approach_foot_ik":
            continue
        for key in ("start_frame", "opening_frame", "end_frame"):
            if (
                key == "start_frame"
                and e.get(key) == prefix
                and e.get("target_body") == 0
                and e.get("kind") == "support"
            ):
                continue
            if key in e and e[key] >= prefix:
                stop = min(stop, e[key])
    return max(prefix + 1, stop)


def _features(model, poses, target):
    import mujoco as mj

    data = mj.MjData(model)
    links = [
        model.body(name).id
        for name in ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "torso_link")
    ]
    anchor = int(model.body_rootid[target]) if target else 0
    joints = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
    sole = [
        np.flatnonzero(
            (model.geom_bodyid == link)
            & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        for link in links[1:3]
    ]
    plane = np.flatnonzero((model.geom_bodyid == 0) & (model.geom_type == mj.mjtGeom.mjGEOM_PLANE))
    if len(plane) != 1 or any(not len(s) for s in sole):
        raise ValueError("Handoff requires G1 sole spheres and one floor")
    positions, yaw, up, clearance = [], [], [], []
    for pose in poses:
        data.qpos[:] = pose
        mj.mj_fwdPosition(model, data)
        rot = data.xmat[anchor].reshape(3, 3)
        positions.append((data.xpos[links[:3]] - data.xpos[anchor]) @ rot)
        axes = data.xmat[links].reshape(-1, 3, 3)
        forward = axes[:3, :, 0] @ rot
        yaw.append(np.arctan2(forward[:, 1], forward[:, 0]))
        up.append(axes[-1, :, 2].copy())
        clearance.append(
            [
                np.min(data.geom_xpos[s, 2] - model.geom_size[s, 0]) - data.geom_xpos[plane[0], 2]
                for s in sole
            ]
        )
    return (np.array(positions), np.array(yaw), np.array(up), poses[:, joints], np.array(clearance))


def _errors(reference, actual, times):
    pos, yaw, up, joints, sole = reference
    other, heading, vertical, angles, gap = actual
    delta = other - pos
    dist = np.linalg.norm(delta, axis=-1)
    degrees = np.abs(np.degrees(np.angle(np.exp(1j * (yaw - heading)))))
    speed = np.linalg.norm(np.diff(delta[:, 0], axis=0), axis=1) / np.diff(times)
    metrics = {
        "pelvis_m": dist[:, 0],
        "heading_deg": degrees[:, 0],
        "foot_m": dist[:, 1:].max(1),
        "foot_deg": degrees[:, 1:].max(1),
        "torso_deg": np.degrees(np.arccos(np.clip((up * vertical).sum(1), -1, 1))),
        "velocity_m_s": np.r_[speed[0], speed],
        "joints_deg": np.degrees(np.sqrt(np.mean((joints - angles) ** 2, axis=1))),
    }
    supported = (np.abs(sole).max(1) <= 0.03) & (np.abs(gap).max(1) <= 0.012)
    return metrics, supported


def assess(model, q, times, measured, prefix, events, target, *, entry=None):
    """Require a short consecutive double stance, including the chosen source frame."""
    if not 2 <= prefix < len(times):
        raise ValueError("Handoff requires two previous frames")
    stop = min(window_end(times, events, prefix), len(measured))
    if stop <= prefix or not np.isfinite(measured[:stop]).all():
        raise ValueError("Missing motor observations at handoff")
    start = max(0, prefix - 3)
    sl = slice(start, stop)
    ref = _features(model, q[sl], target)
    actual = _features(model, measured[sl], target)
    metrics, support = _errors(ref, actual, times[sl])
    rows = []
    for frame in range(prefix, stop):
        i = frame - start
        if np.any(np.abs(ref[-1][i]) > 0.03):
            break
        if entry is not None and frame != entry:
            continue
        period = slice(max(0, i - 2), i + 1)
        errors = {name: float(np.max(vals[period])) for name, vals in metrics.items()}
        score = max(errors[name] / bound for name, bound in LIMITS.items())
        stable = bool(np.all(support[period]))
        rows.append(
            {
                "frame": frame,
                "source_frame": frame - prefix,
                "errors": errors,
                "near_floor": stable,
                "score": score,
                "passed": stable and score <= 1,
            }
        )
    if not rows:
        raise ValueError("No eligible double stance before the first interaction")
    return min(rows, key=lambda r: (not r["near_floor"], r["score"], r["frame"]))


def select(model, q, times, prefix, events, target, probe):
    """Probe full commands from reset. Never write measured poses into a reference."""
    stop = window_end(times, events, prefix)
    trials = []
    best = None
    boundary = prefix
    for scale in (1.0, 0.88, 1.12):
        clock = approach_clock(times, boundary, scale)
        states = probe(q, clock, stop)
        if len(states) <= prefix:
            trials.append({"scale": scale, "passed": False, "reason": "incomplete_approach"})
            continue
        result = assess(model, q, clock, states, prefix, events, target)
        trials.append(dict(scale=scale, clock_boundary=boundary, **result))
        if scale == 1:
            boundary = result["frame"]
        rank = (not result["near_floor"], result["score"])
        if best is None or rank < best[0]:
            best = (rank, clock, trials[-1])
        if result["passed"]:
            break
    if best is None:
        return times, {"passed": False, "trials": trials, "reason": "no_completed_approach"}
    return best[1], dict(**best[2], trials=trials, limits=LIMITS)
