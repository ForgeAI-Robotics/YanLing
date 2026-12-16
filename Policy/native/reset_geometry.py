"""Planar yaw augmentation for MuJoCo free joints at episode initialization."""

import torch


def rotate_xy(xy, angle):
    c, s = angle.cos(), angle.sin()
    x, y = xy.unbind(1)
    return torch.stack((c * x - s * y, s * x + c * y), 1)


def yaw_quat(q, angle):
    """Pre-multiply a batch of scalar-first quaternions by world yaw in radians."""
    c, s = (angle / 2).cos(), (angle / 2).sin()
    w, x, y, z = q.unbind(1)
    return torch.stack((c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), 1)


def turn_carrier(pose, velocity, pivot, angle):
    """Rotate a free joint in place by the inverse fixture yaw.

    The caller supplies views into a fresh batch of reset states. Apply this
    transform to the robot and any carried object with the same pivot and
    angle. Free-joint angular velocity is in the local frame.
    """
    n = pose.shape[0]
    if (
        pose.shape != (n, 7)
        or velocity.shape != (n, 6)
        or pivot.shape != (n, 2)
        or angle.shape != (n,)
    ):
        raise ValueError("Expected batched free-joint poses, velocities, XY pivots and yaw")
    pose[:, :2] = pivot + rotate_xy(pose[:, :2] - pivot, -angle)
    pose[:, 3:] = yaw_quat(pose[:, 3:], -angle)
    velocity[:, :2] = rotate_xy(velocity[:, :2], -angle)
