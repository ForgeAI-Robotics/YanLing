"""Human motion constraints for SMPL-X planning, refinement and validation."""

import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation

BODY_JERK_JOINTS = {"pelvis": 0, "left_ankle": 7, "right_ankle": 8, "left_wrist": 20, "right_wrist": 21}
BODY_JERK_WEIGHT = 0.003


def arm_reach_metrics(joints, wrist_targets, frames, *, reach_slack_m=.010, tracking_limit_m=.030):
    """Audit final SMPL-X joints against the unmodified wrist goal."""
    joints = np.asarray(joints)
    wrist_targets = np.asarray(wrist_targets)
    frames = np.asarray(frames, dtype=int)
    if (
        joints.ndim != 3 or joints.shape[1] < 22 or joints.shape[2] != 3
        or frames.ndim != 1 or len(frames) == 0
        or np.any((frames < 0) | (frames >= len(joints)))
        or wrist_targets.shape != (len(joints), 3)
        or not np.isfinite(wrist_targets[frames]).all()
        or not np.isfinite(joints[frames, :22]).all()
    ):
        raise ValueError("Arm reach audit requires finite, frame-aligned joints and wrist targets")
    shoulder, elbow, wrist = (joints[frames, index] for index in (17, 19, 21))
    upper = shoulder - elbow
    forearm = wrist - elbow
    upper_length = np.linalg.norm(upper, axis=-1)
    forearm_length = np.linalg.norm(forearm, axis=-1)
    target_distance = np.linalg.norm(wrist_targets[frames] - shoulder, axis=-1)
    inner = np.abs(upper_length - forearm_length)
    outer = upper_length + forearm_length
    reach_error = np.maximum.reduce((inner - target_distance, target_distance - outer,
                                     np.zeros_like(target_distance)))
    tracking_error = np.linalg.norm(wrist_targets[frames] - wrist, axis=-1)
    cosine = np.sum(upper * forearm, axis=-1) / np.maximum(upper_length * forearm_length, 1e-8)
    elbow_flexion = 180 - np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    torso = joints[frames, 9] - joints[frames, 0]
    torso_inclination = np.rad2deg(np.arctan2(np.linalg.norm(torso[:, :2], axis=-1), torso[:, 2]))
    return {
        "status": "evaluated",
        "evaluated_frames": len(frames),
        "reach_slack_m": reach_slack_m,
        "tracking_limit_m": tracking_limit_m,
        "peak_unreachable_distance_m": float(reach_error.max()),
        "peak_wrist_tracking_error_m": float(tracking_error.max()),
        "unreachable_frames": frames[reach_error > reach_slack_m].tolist(),
        "missed_target_frames": frames[tracking_error > tracking_limit_m].tolist(),
        "min_elbow_flexion_deg": float(elbow_flexion.min()),
        "max_torso_inclination_deg": float(torso_inclination.max()),
    }


def minimum_jerk_phase(times, start, end):
    """Unit displacement with zero velocity and acceleration at both endpoints."""
    phase = np.clip((np.asarray(times) - start) / max(end - start, 1e-9), 0, 1)
    return phase**3 * (10 + phase * (-15 + 6 * phase))


def trajectory_jerk(positions, sample_period):
    """Third time difference in Cartesian space, compatible with NumPy and Torch."""
    velocity = (positions[1:] - positions[:-1]) / sample_period
    acceleration = (velocity[1:] - velocity[:-1]) / sample_period
    return (acceleration[1:] - acceleration[:-1]) / sample_period


def body_jerk_rms(joints, fps):
    jerk = trajectory_jerk(joints[:, list(BODY_JERK_JOINTS.values())], 1 / fps)
    rms = np.sqrt(np.mean(np.sum(jerk**2, axis=-1), axis=0))
    return {name: float(value) for name, value in zip(BODY_JERK_JOINTS, rms, strict=True)}


def align_directions(source, target):
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis, axis=-1, keepdims=True)
    cosine = np.sum(source * target, axis=-1, keepdims=True)
    antipodal = (sine[:, 0] < 1e-8) & (cosine[:, 0] < 0)
    if antipodal.any():
        aligned = source[antipodal]
        basis = np.eye(3)[np.abs(aligned).argmin(axis=-1)]
        perpendicular = np.cross(aligned, basis)
        axis[antipodal] = perpendicular / np.linalg.norm(perpendicular, axis=-1, keepdims=True)
    axes = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-8)
    return Rotation.from_rotvec(axes * np.arctan2(sine, cosine)).as_matrix()


def arm_frames(shoulder, wrist, requested, baseline_elbow, baseline_shoulder, upper_offset, fore_offset):
    """Place the elbow on the reach circle and distribute aiming to the arm."""
    upper = np.linalg.norm(upper_offset)
    forearm = np.linalg.norm(fore_offset)
    reach = wrist - shoulder
    distance = np.linalg.norm(reach, axis=-1, keepdims=True)
    azimuth = reach / np.maximum(distance, 1e-8)
    distance = np.clip(distance, abs(upper - forearm) + 0.002, upper + forearm - 0.002)
    wrist = shoulder + distance * azimuth
    along = (upper**2 - forearm**2 + distance**2) / (2 * distance)
    radius = np.sqrt(np.maximum(upper**2 - along**2, 0))
    center = shoulder + along * azimuth
    desired_forearm = requested @ (fore_offset / forearm)
    desired_elbow = wrist - forearm * desired_forearm
    pole = 0.88 * (desired_elbow - center) + 0.12 * (baseline_elbow - center)
    pole -= (pole * azimuth).sum(-1, keepdims=True) * azimuth
    elbow = center + radius * pole / np.maximum(np.linalg.norm(pole, axis=-1, keepdims=True), 1e-8)
    target_upper = (elbow - shoulder) / upper
    target_forearm = (wrist - elbow) / forearm
    upper_rotation = align_directions(baseline_shoulder @ (upper_offset / upper), target_upper) @ baseline_shoulder
    fore_rotation = align_directions(desired_forearm, target_forearm) @ requested
    return upper_rotation, fore_rotation, wrist


def comfortable_carry_offset(joints, rotations, grip_wrist, separation=None):
    """Choose a nearby initial carry position with a smaller local wrist bend."""
    upper = rotations[0, 17].T @ (joints[0, 19] - joints[0, 17])
    fore = rotations[0, 19].T @ (joints[0, 21] - joints[0, 19])
    motion = np.broadcast_to(grip_wrist, (len(joints), 3, 3))
    clearance = np.zeros(3) if separation is None else np.asarray(separation)
    best = None
    horizontal = [-.06, -.03, 0., .03, .06]
    # Lateral clearance can put a low carry near the arm's reach limit.
    # Include higher carry positions so the elbow can bend without wrist strain.
    vertical = [-.06, -.03, 0., .03, .06]
    max_shift = 0.075
    if np.linalg.norm(clearance) > 1e-8:
        vertical.extend([.075, .09])
        max_shift = 0.10
    for offset in np.array(np.meshgrid(horizontal, horizontal, vertical)).reshape(3, -1).T:
        shift = np.linalg.norm(offset)
        if shift > max_shift or offset @ clearance < -1e-8:
            continue
        desired = joints[:, 21] + clearance + offset
        _, fore_rotation, actual = arm_frames(joints[:, 17], desired, motion, joints[:, 19],
                                               rotations[:, 17], upper, fore)
        reach_error = np.linalg.norm(actual - desired, axis=-1).max()
        angle = Rotation.from_matrix(fore_rotation.transpose(0, 2, 1) @ motion).magnitude().max()
        key = (max(reach_error - 0.004, 0), max(angle - np.deg2rad(34), 0), shift)
        if best is None or key < best[0]:
            best = key, clearance + offset
    return best[1]


def comfortable_release_height(goal, wrist_offset, grip_wrist, joints, rotations):
    """Raise the release along the same drop line when it relaxes the wrist."""
    upper = rotations[0, 17].T @ (joints[0, 19] - joints[0, 17])
    fore = rotations[0, 19].T @ (joints[0, 21] - joints[0, 19])
    motion = np.broadcast_to(grip_wrist, (len(joints), 3, 3))
    best = None
    for rise in np.linspace(0, .18, 19):
        wrist = np.broadcast_to(goal + wrist_offset + [0, 0, rise], (len(joints), 3))
        _, fore_rotation, actual = arm_frames(joints[:, 17], wrist, motion, joints[:, 19],
                                               rotations[:, 17], upper, fore)
        reach_error = np.linalg.norm(actual - wrist, axis=-1).max()
        angle = Rotation.from_matrix(fore_rotation.transpose(0, 2, 1) @ motion).magnitude().max()
        key = (max(reach_error - 0.004, 0), max(angle - np.deg2rad(31), 0), rise)
        if best is None or key < best[0]:
            best = key, rise
    return goal + [0, 0, best[1]]


def restore_arm_after_release(solved, original, joints, times, start, end):
    """Return to the body solution with matched position, velocity and acceleration."""
    first = max(2, int(np.searchsorted(times, start)))
    last = min(len(times) - 1, int(np.searchsorted(times, end)))
    if first >= last:
        return solved
    history = slice(first - 2, first + 1)
    baseline = Rotation.from_rotvec(original[history, joints].reshape(-1, 3))
    corrected = Rotation.from_rotvec(solved[history, joints].reshape(-1, 3))
    offsets = (corrected * baseline.inv()).as_rotvec().reshape(3, len(joints), 3)
    dt = times[first] - times[first - 1]
    velocity = (3 * offsets[2] - 4 * offsets[1] + offsets[0]) / (2 * dt)
    acceleration = (offsets[2] - 2 * offsets[1] + offsets[0]) / dt**2
    zero = np.zeros_like(offsets[2])
    recovery = BPoly.from_derivatives(
        [times[first], times[last]], [[offsets[2], velocity, acceleration], [zero, zero, zero]],
    )
    frames = slice(first + 1, last)
    fading = Rotation.from_rotvec(recovery(times[frames]).reshape(-1, 3))
    relaxed = Rotation.from_rotvec(original[frames, joints].reshape(-1, 3))
    result = solved.copy()
    result[frames, joints] = (fading * relaxed).as_rotvec().reshape(-1, len(joints), 3)
    result[last:, joints] = original[last:, joints]
    return result


def arm_acceleration(angles, fps):
    names = ("right_shoulder", "right_elbow", "right_wrist")
    pose = Rotation.from_rotvec(angles[:, [17, 19, 21]].reshape(-1, 3)).as_matrix()
    pose = pose.reshape(-1, len(names), 3, 3)
    increments = pose[1:] @ pose[:-1].transpose(0, 1, 3, 2)
    velocity = Rotation.from_matrix(increments.reshape(-1, 3, 3)).as_rotvec().reshape(-1, len(names), 3) * fps
    acceleration = np.linalg.norm(np.diff(velocity, axis=0), axis=-1) * fps
    peaks = acceleration.argmax(axis=0)
    return {
        name: {"peak_rad_s2": float(acceleration[peak, joint]), "frame": int(peak + 1)}
        for joint, (name, peak) in enumerate(zip(names, peaks, strict=True))
    }


def release_wrist_metrics(local_pose, forearm_axis, object_rotation, bottle_axis, opening, detachment, fps):
    pose = Rotation.from_rotvec(local_pose)
    radians = pose.magnitude()
    axis = np.asarray(forearm_axis, dtype=float)
    axis /= np.linalg.norm(axis)
    q = pose.as_quat()
    twist = 2 * np.arctan2(np.abs(q[:, :3] @ axis), np.abs(q[:, 3]))
    wrist_window = pose[opening:min(len(local_pose), detachment + round(0.20 * fps) + 1)]
    release_change = (wrist_window * wrist_window[0].inv()).magnitude()
    held_axis_z = (object_rotation[:detachment + 1] @ bottle_axis)[:, 2]
    return {
        "max_local_wrist_angle_deg": float(np.rad2deg(radians.max())),
        "max_local_wrist_twist_deg": float(np.rad2deg(twist.max())),
        "wrist_change_through_release_deg": float(np.rad2deg(release_change.max())),
        "max_held_bottle_tilt_from_horizontal_deg": float(
            np.rad2deg(np.arcsin(np.clip(np.abs(held_axis_z).max(), 0, 1)))
        ),
    }


def wrist_violations(metrics):
    # Conservative motion-generation targets in the SMPL-X joint frame.
    limits = {"max_local_wrist_angle_deg": 50, "max_local_wrist_twist_deg": 24,
              "wrist_change_through_release_deg": 15,
              "max_held_bottle_tilt_from_horizontal_deg": 5}
    failures = [key for key, limit in limits.items() if metrics[key] > limit]
    if (metrics.get("min_carry_palm_medial_cosine", 1.) < np.sqrt(.5)
            or metrics.get("min_palm_inward_cosine", 1.) < .5):
        failures.append("palm_facing_away_from_body")
    return failures
