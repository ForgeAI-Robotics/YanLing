"""Plan alternating, level-ground footsteps backwards from a verified stance."""

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.retargeting.support import swing_path


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def plan(feet, rotations, root, offset, yaw_deg, width_delta, dt, *, swing_scale=1.0):
    """Offset is in the terminal pelvis frame. Final foot poses are exact."""
    heading = Rotation.from_quat(np.roll(root[3:7], -1)).as_euler("ZYX")[0]
    yaw = np.deg2rad(yaw_deg)
    distance = np.linalg.norm(offset)
    if (
        dt <= 0
        or not 1 <= swing_scale <= 2
        or not np.isfinite([*offset, yaw, width_delta, dt]).all()
        or distance > 1.6
        or abs(yaw_deg) > 60
    ):
        raise ValueError("Invalid approach extent")
    # A single step requires one foot already at its interaction anchor.
    n = (
        1
        if distance <= 0.085 and abs(yaw_deg) <= 5
        else max(2, 1 + int(np.ceil(max(distance / 0.21, abs(yaw_deg) / 14))))
    )
    first = 1 if offset[1] > 0 else 0
    order = [(first + j) % 2 for j in range(n)]
    final = np.column_stack([feet, np.degrees(np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0]))])

    def anchor(side, remaining):
        goal = final[side].copy()
        lateral = (0.5 - side) * width_delta
        local = rotate(feet[side, :2] - root[:2], -heading)
        start = rotate(local + [0, lateral], yaw) - local + offset
        if n == 1:
            start = 2 * np.asarray(offset) if side == first else np.zeros(2)
        goal[:2] += rotate(start * remaining, heading)
        goal[3] += yaw_deg * remaining if n > 1 else 0
        return goal

    initial = [anchor(s, 1) for s in (0, 1)]
    last = np.array(initial)
    steps = [[], []]
    cursor = max(2, round(0.54 / dt))
    phases = []
    for i, side in enumerate(order):
        goal = anchor(side, max(0, 1 - (i + 1) / max(1, n - 1)))
        length = float(np.linalg.norm(goal[:2] - last[side, :2]))
        if length > 0.52:
            raise ValueError("Step exceeds reach")
        end = cursor + max(8, round(swing_scale * (0.34 + 0.44 * length) / dt))
        steps[side].append((cursor, end, goal, min(0.078, 0.041 + 0.086 * length)))
        phases.append((side, cursor, end))
        last[side] = goal
        cursor = end + max(1, round(0.18 / dt))
    count = cursor + max(4, round(0.44 * swing_scale / dt))
    paths = np.stack([swing_path(count, initial[s], steps[s]) for s in (0, 1)], axis=1)
    yaw_path = np.radians((paths[:, :, 3] - final[:, 3]).mean(1))
    offset_path = (paths[:, :, :2] - feet[:, :2]).mean(1)
    left = paths[:, 0, :2] - paths[:, 1, :2]
    if (
        np.min(left[:, 1] * np.cos(heading + yaw_path) - left[:, 0] * np.sin(heading + yaw_path))
        < 0.115
    ):
        raise ValueError("Crossed or narrow stance")
    return paths, phases, offset_path, yaw_path
