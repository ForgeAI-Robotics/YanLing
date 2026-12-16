"""Source-first fidelity: task success cannot override a mismatched demonstration."""

import numpy as np

BINDINGS = [
    ("left_shoulder_pitch_link", 16),
    ("right_shoulder_pitch_link", 17),
    ("left_elbow_link", 18),
    ("right_elbow_link", 19),
    ("left_wrist_yaw_link", 20),
    ("right_wrist_yaw_link", 21),
    ("left_hip_pitch_link", 1),
    ("right_hip_pitch_link", 2),
    ("left_knee_link", 4),
    ("right_knee_link", 5),
    ("left_ankle_pitch_link", 7),
    ("right_ankle_pitch_link", 8),
]
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
SIDES = ("left", "right")


def assess(
    model,
    states,
    source_reference,
    times,
    source_times,
    human_joints,
    body_scale,
    body_ground,
    finger_targets,
    hand_observed,
    *,
    events=(),
    min_body_overlap=0.65,
    max_finger_error_m=0.03,
    max_object_error_m=0.1,
    max_release_error_m=0.02,
):
    import mujoco

    if len(states) != len(source_times) or not np.allclose(times, source_times, atol=1e-6):
        return {"passed": False, "failure_codes": ["source_timeline_changed"]}
    if finger_targets is None:
        return {"passed": False, "failure_codes": ["missing_source_finger_targets"]}
    data = mujoco.MjData(model)
    finger_targets = np.asarray(finger_targets)
    hand_observed = np.asarray(hand_observed, dtype=bool)
    if not np.isfinite(finger_targets[hand_observed]).all():
        return {"passed": False, "failure_codes": ["nonfinite_source_finger_targets"]}
    source = np.asarray(human_joints) * body_scale
    source = source.copy()
    source[..., 2] -= body_ground * body_scale
    # Same PCK principle as WholeBody, in reconstructed 3D for this adapter.
    # No per-frame re-alignment or time warping can hide a changed trajectory.
    height = max(float(np.median(np.ptp(source[:, :22, 2], axis=1))), 0.1)
    body_errors = []
    robot_tips = np.full(finger_targets.shape, np.nan)
    object_errors = {}
    object_joints = [
        j
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        and model.body(model.jnt_bodyid[j]).name.startswith("object_")
    ]
    offsets = np.array([[-0.004, 0, 0.048]] + [[0.016, 0, 0.037]] * 4)
    for frame, q in enumerate(states):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        body_errors.append(
            [
                np.linalg.norm(data.xpos[model.body(name).id] - source[frame, j])
                for name, j in BINDINGS
            ]
        )
        for side_id, side in enumerate(SIDES):
            if not hand_observed[frame, side_id]:
                continue
            base = model.body(side + "_o6_hand_base_link").id
            local = np.stack(
                [
                    (
                        data.xpos[model.body(side + "_o6_" + digit + "_distal").id]
                        + data.xmat[model.body(side + "_o6_" + digit + "_distal").id].reshape(3, 3)
                        @ offset
                        - data.xpos[base]
                    )
                    @ data.xmat[base].reshape(3, 3)
                    for digit, offset in zip(DIGITS, offsets, strict=True)
                ]
            )
            robot_tips[frame, side_id] = local
        for j in object_joints:
            a = model.jnt_qposadr[j]
            name = model.body(model.jnt_bodyid[j]).name
            object_errors.setdefault(name, []).append(
                float(np.linalg.norm(q[a : a + 3] - source_reference[frame, a : a + 3]))
            )
    body_errors = np.asarray(body_errors)
    overlap = float(np.mean(body_errors <= 0.1 * height))
    hand_errors = np.linalg.norm(robot_tips - finger_targets, axis=-1)
    hand_p95 = {
        side: np.percentile(hand_errors[hand_observed[:, i], i], 95, axis=0).tolist()
        if np.any(hand_observed[:, i]) else None
        for i, side in enumerate(SIDES)
    }
    object_p95 = {name: float(np.percentile(rows, 95)) for name, rows in object_errors.items()}
    per_part = {
        name: float(np.mean(body_errors[:, i] <= 0.1 * height))
        for i, (name, _) in enumerate(BINDINGS)
    }
    worst_frame, worst_part = np.unravel_index(body_errors.argmax(), body_errors.shape)
    failures = []
    if overlap < min_body_overlap or min(per_part.values()) < 0.5:
        failures.append("body_motion_disagrees_with_source")
    for side, values in hand_p95.items():
        if values is None:
            failures.append(side + "_hand_unobserved")
        elif max(values) > max_finger_error_m:
            failures.append(side + "_hand_shape_disagrees_with_source")
    if any(v > max_object_error_m for v in object_p95.values()):
        failures.append("object_motion_disagrees_with_source")
    releases = []
    for event in events:
        opening, end = event.get("opening_frame"), event.get("end_frame")
        effector = event["effector"]
        if opening is None or effector not in ("left_hand", "right_hand"):
            continue
        side = effector.split("_", 1)[0]
        i = SIDES.index(side)
        outcome = {"effector": effector, "opening_frame": opening, "detachment_frame": end}
        observed = (
            end is not None and 0 <= opening < end < len(times)
            and hand_observed[opening, i] and hand_observed[end, i]
        )
        if not observed:
            outcome["status"] = "missing_release_observations"
            failures.append(side + "_release_unobserved")
        else:
            frames = np.flatnonzero(hand_observed[opening:end + 1, i]) + opening
            actual = robot_tips[frames, i] - robot_tips[opening, i]
            expected = finger_targets[frames, i] - finger_targets[opening, i]
            error = np.linalg.norm(actual - expected, axis=-1)
            frame_i, digit = np.unravel_index(error.argmax(), error.shape)
            peak = float(error[frame_i, digit])
            outcome.update(
                status="passed" if peak <= max_release_error_m else "failed",
                sampled_frames=len(frames),
                worst_frame=int(frames[frame_i]),
                worst_digit=DIGITS[digit],
                max_displacement_error_m=peak,
                detachment_error_m_by_digit=dict(zip(DIGITS, error[-1].tolist(), strict=True)),
            )
            if peak > max_release_error_m:
                failures.append(side + "_release_motion_disagrees_with_source")
        releases.append(outcome)
    return {
        "passed": not failures,
        "failure_codes": list(dict.fromkeys(failures)),
        "body_source_3d_pck": overlap,
        "body_pck_by_part": per_part,
        "body_error_p95_m": float(np.percentile(body_errors, 95)),
        "body_worst_observation": {
            "frame": int(worst_frame),
            "body": BINDINGS[worst_part][0],
            "error_m": float(body_errors[worst_frame, worst_part]),
        },
        "hand_error_p95_m_by_digit": hand_p95,
        "hand_release_fidelity": releases,
        "object_error_p95_m": object_p95,
        "source_timeline_preserved": True,
        "thresholds": {
            "min_body_overlap": min_body_overlap,
            "max_finger_error_m": max_finger_error_m,
            "max_object_error_m": max_object_error_m,
            "max_release_error_m": max_release_error_m,
        },
        "limitations": [
            "3D agreement is against reconstructed input motion, not ground-truth human motion or measured 2D reprojection.",
            "No task-success reward enters this fidelity score.",
        ],
    }
