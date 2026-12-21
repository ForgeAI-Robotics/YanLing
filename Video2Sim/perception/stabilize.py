"""Stabilize camera-derived motion without introducing new observations."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def _limit(delta, bound):
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    return delta * np.minimum(1.0, bound / np.maximum(length, 1e-12))


def _body_rotation(values, sigma, steps):
    # Align antipodal quaternion signs before a centered, zero-lag filter.
    n = len(values)
    q = Rotation.from_rotvec(values.reshape(-1, 3)).as_quat().reshape(n, -1, 4)
    flips = (q[1:] * q[:-1]).sum(axis=-1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1), axis=0)[..., None]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    targets = Rotation.from_quat(q.reshape(-1, 4))
    count = q.shape[1]
    previous = targets[:count]
    out = [previous.as_rotvec()]
    for i, bound in enumerate(steps, 1):
        target = targets[i * count : (i + 1) * count]
        delta = (previous.inv() * target).as_rotvec()
        previous = previous * Rotation.from_rotvec(_limit(delta, bound))
        out.append(previous.as_rotvec())
    return np.asarray(out, dtype=values.dtype).reshape(values.shape)


def stabilize(motion, settings):
    """Filter a uniform timeline. Hold local finger rotations, never world wrist positions."""
    times = motion["time_s"]
    dt = np.diff(times)
    if not len(dt) or not np.all(dt > 0) or not np.allclose(dt, dt[0], atol=1e-6):
        raise ValueError("Stabilization requires a uniform increasing clock")
    width = float(settings.get("body_sigma_s", 0.04))
    speed = float(settings.get("translation_m_s", 3.0))
    angular = float(settings.get("body_rad_s", 12.0))
    finger = float(settings.get("finger_rad_s", 15.0))
    tau = float(settings.get("finger_tau_s", 0.025))
    limits = np.array([width, speed, angular, finger, tau])
    if not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("Motion smoothing parameters must be positive and finite")
    result = dict(motion)
    sigma = width / dt[0]
    target = gaussian_filter1d(motion["translation"], sigma, axis=0, mode="nearest")
    for i, step in enumerate(dt, 1):
        target[i] = target[i - 1] + _limit(target[i] - target[i - 1], speed * step)
    result["translation"] = target
    for key in ("root_axis_angle", "body_axis_angle"):
        result[key] = _body_rotation(motion[key], sigma, dt * angular)

    observed = np.asarray(motion["hand_observed"], dtype=bool)
    held = np.maximum.accumulate(observed, axis=0) & ~observed
    pose = np.zeros_like(motion["hand_axis_angle"])
    for side in (0, 1):
        for i, visible in enumerate(observed[:, side]):
            if not visible:
                if i:
                    pose[i, side] = pose[i - 1, side]
                continue
            current = motion["hand_axis_angle"][i, side]
            if not i:
                pose[i, side] = current
                continue
            previous = Rotation.from_rotvec(pose[i - 1, side].reshape(-1, 3))
            target_rotation = Rotation.from_rotvec(current.reshape(-1, 3))
            delta = (previous.inv() * target_rotation).as_rotvec()
            step = dt[i - 1]
            update = _limit(-np.expm1(-step / tau) * delta, finger * step)
            pose[i, side] = (previous * Rotation.from_rotvec(update)).as_rotvec().ravel()
    result["hand_axis_angle"] = pose
    result["hand_held"] = held
    if "hand_betas" in motion:
        shape = motion["hand_betas"].copy()
        for i in range(1, len(times)):
            shape[i, held[i]] = shape[i - 1, held[i]]
        result["hand_betas"] = shape
    return result
