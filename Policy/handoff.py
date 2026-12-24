"""Fit a short standing handoff from measured multi-stance motor rollouts."""

import numpy as np


def features(joints, gravity):
    """No world translation, object state or foot force is required."""
    x = np.concatenate((joints, gravity), axis=-1)
    if x.shape[-1] != 32 or not np.isfinite(x).all():
        raise ValueError("Expected 29 body joints and three gravity components")
    # Nonlinear leg geometry couples flexion with stance width and pitch.
    legs = x[..., :12]
    i, j = np.triu_indices(12)
    return np.concatenate((x, legs[..., i] * legs[..., j], np.ones_like(x[..., :1])), axis=-1)


def fit(joints, velocity, gravity, targets, ridge=1e-5):
    """Ridge regression of body feedforward commands and feedback setpoints."""
    if (
        joints.ndim != 3
        or joints.shape[-1] != 29
        or min(joints.shape[:2]) < 2
        or velocity.shape != joints.shape
        or targets.shape != joints.shape
        or gravity.shape != (len(joints), 3)
        or not ridge > 0
    ):
        raise ValueError("Expected aligned standing episodes")
    x = features(joints[:, 0], gravity)
    y = np.concatenate((targets, joints, velocity), axis=-1)
    if not np.isfinite(y).all():
        raise ValueError("Invalid standing data")
    penalty = np.eye(x.shape[1]) * ridge
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y.reshape(len(x), -1)).reshape(
        x.shape[1], *y.shape[1:]
    )


def predict(weights, initial, gravity):
    return np.split(np.tensordot(features(initial, gravity), weights, axes=1), 3, axis=-1)
