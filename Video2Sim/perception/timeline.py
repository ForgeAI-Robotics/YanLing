"""Resample variable-rate observations explicitly before uniform-rate retargeting."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def uniform_motion(motion):
    source = motion["time_s"]
    dt = float(np.median(np.diff(source)))
    if np.allclose(np.diff(source), dt, atol=1e-4):
        return motion
    target = np.linspace(source[0], source[-1], round((source[-1] - source[0]) / dt) + 1)
    result = dict(motion)
    result["source_time_s"] = source.copy()
    result["time_s"] = target
    result["translation"] = np.stack(
        [np.interp(target, source, motion["translation"][:, i]) for i in range(3)], axis=1
    )
    for key in ("root_axis_angle", "body_axis_angle", "hand_axis_angle"):
        shape = motion[key].shape[1:]
        joints = motion[key].reshape(len(source), -1, 3)
        values = [
            Slerp(source, Rotation.from_rotvec(joints[:, j]))(target).as_rotvec()
            for j in range(joints.shape[1])
        ]
        result[key] = np.stack(values, axis=1).reshape((len(target),) + shape)
    right = np.searchsorted(source, target).clip(0, len(source) - 1)
    left = (right - 1).clip(0, len(source) - 1)
    nearest = np.where(abs(source[left] - target) < abs(source[right] - target), left, right)
    result["hand_observed"] = motion["hand_observed"][nearest]
    if "hand_betas" in motion:
        result["hand_betas"] = motion["hand_betas"][nearest]
    result["timeline_provenance"] = (
        "Uniform resampling: linear translation, SO(3) rotation, nearest observation mask"
    )
    return result
