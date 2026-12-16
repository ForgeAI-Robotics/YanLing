"""Align a scene-bound G1/O6 interaction proposal to its verified human take."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation, Slerp

from .human_prior import directions, measure, metrics, refine


def check_source(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Input footage does not match the observation manifest")
    return expected


def contact_clock(count, length, anchors):
    """Interpolate matched source and proposal frames without stretching a recovery tail."""
    pairs = np.asarray(anchors, float)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2 or not np.isfinite(pairs).all():
        raise ValueError("Need finite paired event frames")
    if (
        np.any(np.diff(pairs, axis=0) <= 0)
        or np.any(pairs[0] != 0)
        or pairs[-1, 0] != count - 1
        or pairs[-1, 1] > length - 1
    ):
        raise ValueError("Invalid event order or coverage")
    return PchipInterpolator(*pairs.T)(np.arange(count)).clip(0, length - 1)


def match_clock(target, robot, source_hz, proposal_hz, anchors=None):
    """Open-end monotone alignment for extended replays with hold/recovery tails."""
    n, m = len(target), len(robot)
    if min(n, m) < 3 or min(source_hz, proposal_hz) <= 0:
        raise ValueError("Invalid reference timeline")
    if anchors is not None:
        return contact_clock(n, m, anchors)
    nominal = np.arange(n) * proposal_hz / source_hz
    if abs(n / source_hz - m / proposal_hz) < 0.1:
        return np.minimum(nominal, m - 1)
    # Local segment comparison avoids camera rotation and scale dependence.
    cost = cdist(target.reshape(n, -1), robot.reshape(m, -1), "sqeuclidean") / target.shape[1]
    speed = proposal_hz / source_hz
    steps = np.arange(0, int(np.ceil(speed * 3)) + 1)
    penalty = 0.018 * (steps / speed - 1) ** 2
    score = np.full(m, np.inf)
    score[0] = 0
    back = np.zeros((n, m), int)
    for i in range(1, n):
        choices = np.full((len(steps), m), np.inf)
        for stride in steps:
            if stride < m:
                choices[stride, stride:] = score[: m - stride] + penalty[stride]
        back[i] = choices.argmin(0)
        score = choices.min(0) + cost[i]
    path = np.zeros(n, int)
    path[-1] = score.argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = path[i] - back[i, path[i]]
    smooth = gaussian_filter1d(path.astype(float), max(1, source_hz * 0.12), mode="nearest")
    smooth[0], smooth[-1] = 0, path[-1]
    if smooth[-1] < min(nominal[-1], m - 1) * 0.5:
        raise ValueError("Alignment covers too little motion")
    return smooth


def resample_scene(model, q, frames):
    """Use the same time map for root, fingers, joints, and all moving objects."""
    import mujoco

    ticks = np.arange(len(q))
    result = np.column_stack([np.interp(frames, ticks, col) for col in q.T])
    for kind, start in zip(model.jnt_type, model.jnt_qposadr, strict=True):
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            start += 3
        elif kind != mujoco.mjtJoint.mjJNT_BALL:
            continue
        rot = Rotation.from_quat(q[:, start : start + 4][:, [1, 2, 3, 0]])
        result[:, start : start + 4] = Slerp(ticks, rot)(frames).as_quat()[:, [3, 0, 1, 2]]
    return result


def reconstruct(model, q, human, source_hz, proposal_hz, *, anchors=None):
    if q.shape != (len(q), model.nq) or not np.isfinite(q).all():
        raise ValueError("Invalid scene proposal")
    target = directions(human)
    robot = measure(model, q)[0]
    frames = match_clock(target, robot, source_hz, proposal_hz, anchors)
    proposal = resample_scene(model, q, frames)
    adjusted, report = refine(model, proposal, human, source_hz)
    linear = np.linspace(0, len(q) - 1, len(human))
    report["uniform_baseline"] = metrics(
        measure(model, resample_scene(model, q, linear))[0], target, source_hz
    )
    report["proposal_frames"] = len(q)
    report["source_frames"] = len(human)
    report["used_until_s"] = float(frames[-1] / proposal_hz)
    report["event_frames"] = anchors
    report["motor_verified"] = False
    return adjusted, frames, report


def fit_interaction(
    source,
    source_hash,
    model,
    human,
    source_hz,
    qpos,
    proposal_hz,
    *,
    anchors=None,
    placement=None,
    grips=(),
    ankle_targets=None,
    smooth_motion=False,
    refine_geometry=False,
    contact_events=None,
):
    """Reuse observed interaction candidates without requiring an upright motor policy."""
    from ..scene.reach_fit import fit_distance
    from .support import fit_support, smooth_upper
    from .surface_repair import repair_arm

    check_source(source, source_hash)
    q, frames, report = reconstruct(model, qpos, human, source_hz, proposal_hz, anchors=anchors)
    report["source_sha256"] = source_hash
    if smooth_motion:
        q = smooth_upper(model, q, source_hz)
    for side, target in (ankle_targets or {}).items():
        q = fit_support(model, q, side, target)
    report["support_sides"] = list(ankle_targets or {})
    report["upper_smoothed"] = smooth_motion
    if placement:
        q, report["placement"] = fit_distance(model, q, **placement)
    report["arm_repairs"] = []
    for grip in grips:
        q, attempt = repair_arm(model, q, hz=source_hz, **grip)
        report["arm_repairs"].append(attempt)
    if refine_geometry:
        from .reference_fit import refine_reference

        q = refine_reference(model, q, source_hz, grips=grips)
        report["geometry_refined"] = True
    if contact_events is not None:
        from .stabilize import fit_supported

        q, report["support_fit"] = fit_supported(
            model, q, np.arange(len(q)) / source_hz, contact_events
        )
    report["final_body"] = metrics(measure(model, q)[0], directions(human), source_hz)
    return q, frames, report
