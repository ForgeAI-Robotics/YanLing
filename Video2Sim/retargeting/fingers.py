"""Map both human hands to the six independently driven channels of each O6."""

import numpy as np
from scipy.optimize import least_squares


def native_palm_landmarks(motion, smplx_dir):
    """Decode supplied SMPL-X hand motion in its own shape model, not zero-shape MANO."""
    import smplx
    import torch
    from smplx.joint_names import JOINT_NAMES

    if smplx_dir is None:
        raise ValueError("Native SMPL-X hand motion requires its SMPL-X model")
    model = smplx.SMPLX(
        str(smplx_dir),
        gender=str(motion["gender"]),
        ext="npz",
        use_pca=False,
        flat_hand_mean=True,
        num_betas=len(motion["betas"]),
    )
    poses = np.concatenate([np.zeros((1, 2, 45)), motion["hand_axis_angle"]])
    sides = []
    for lo in range(0, len(poses), 64):
        h = torch.as_tensor(poses[lo : lo + 64], dtype=torch.float32)
        n = len(h)
        zeros = torch.zeros((n, 3))
        with torch.no_grad():
            result = model(
                global_orient=zeros,
                body_pose=torch.zeros((n, 63)),
                left_hand_pose=h[:, 0],
                right_hand_pose=h[:, 1],
                jaw_pose=zeros,
                leye_pose=zeros,
                reye_pose=zeros,
                expression=torch.zeros((n, 10)),
                betas=torch.as_tensor(motion["betas"][None], dtype=torch.float32).expand(n, -1),
            )
        points = result.joints.numpy()
        sides.append(
            np.stack(
                [
                    points[
                        :,
                        [
                            JOINT_NAMES.index(side + "_" + d)
                            for d in ("thumb", "index", "middle", "ring", "pinky")
                        ],
                    ]
                    - points[:, JOINT_NAMES.index(side + "_wrist"), None]
                    for side in ("left", "right")
                ],
                axis=1,
            )
        )
    points = np.concatenate(sides)
    return points[1:], points[0]


def palm_landmarks(motion, mano_dir, smplx_dir=None):
    if motion.get("hand_model") == "smplx_native":
        return native_palm_landmarks(motion, smplx_dir)
    import smplx
    import torch
    from smplx.vertex_ids import vertex_ids

    tips = [vertex_ids["mano"][digit] for digit in ("thumb", "index", "middle", "ring", "pinky")]
    # MANO native joint order: wrist, index, middle, little, ring, thumb.
    chord = motion.get("hand_model") == "chord_mano"
    landmarks = []
    neutrals = []
    for side in range(2):
        model = smplx.MANO(
            str(mano_dir), is_rhand=chord or bool(side), use_pca=False, flat_hand_mean=True
        )
        if side == 0 and not chord:
            # Match the WholeBody MANO left-hand shape-basis convention.
            with torch.no_grad():
                model.shapedirs[:, 0, :] *= -1
        shape = np.asarray(motion.get("hand_betas", np.zeros((len(motion["time_s"]), 2, 10))))[
            :, side
        ]
        shapes = np.concatenate([shape[:1], shape])
        poses = np.concatenate([np.zeros((1, 45)), motion["hand_axis_angle"][:, side]])
        if chord and side == 0:
            # The clip stores anatomical left rotations for SMPL-X. Undo that
            # basis change for right MANO, then reflect the physical landmarks.
            poses.reshape(-1, 15, 3)[..., 1:] *= -1
        points = []
        for lo in range(0, len(poses), 64):
            with torch.inference_mode():
                batch = torch.tensor(poses[lo : lo + 64], dtype=torch.float32)
                out = model(
                    hand_pose=batch,
                    global_orient=torch.zeros((len(batch), 3)),
                    betas=torch.as_tensor(shapes[lo : lo + len(batch)], dtype=torch.float32),
                    transl=torch.zeros((len(batch), 3)),
                )
            # Finger tips are mesh vertices, not the last joint of each finger.
            p = out.vertices[:, tips].numpy() - out.joints[:, :1].numpy()
            if chord and side == 0:
                p[..., 0] *= -1
            points.append(p)
        points = np.concatenate(points)
        neutrals.append(points[0])
        landmarks.append(points[1:])
    return np.stack(landmarks, axis=1), np.stack(neutrals)


def fit(motion, robot, qpos, mano_dir, output, smplx_dir=None):
    import mujoco

    source, neutral = palm_landmarks(motion, mano_dir, smplx_dir)
    data = mujoco.MjData(robot)
    q = qpos.copy()
    errors = np.zeros((len(q), 2, 5))
    raw_errors = errors.copy()
    rotations, scales, source_targets = [], [], []
    digits = ("thumb", "index", "middle", "ring", "pinky")
    for side_id, side in enumerate(("left", "right")):
        names = [f"{side}_o6_thumb_cmc_yaw", f"{side}_o6_thumb_cmc_pitch"] + [
            f"{side}_o6_{f}_mcp_pitch" for f in digits[1:]
        ]
        ids = np.array([robot.joint(name).id for name in names])
        addresses = robot.jnt_qposadr[ids]
        bounds = robot.jnt_range[ids].copy()
        base = robot.body(f"{side}_o6_hand_base_link").id
        distal = [robot.body(f"{side}_o6_{f}_distal").id for f in digits]
        # Robot-specific tip offsets; not a task-specific grasp trajectory.
        offsets = np.array([[-0.004, 0, 0.048]] + [[0.016, 0, 0.037]] * 4)
        couplings = [
            i
            for i in range(robot.neq)
            if robot.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and robot.eq_obj2id[i] in ids
        ]

        def apply(
            x, addresses=addresses, couplings=couplings, base=base, distal=distal, offsets=offsets
        ):
            data.qpos[addresses] = x
            for i in couplings:
                a, b = robot.eq_obj1id[i], robot.eq_obj2id[i]
                data.qpos[robot.jnt_qposadr[a]] = np.polynomial.polynomial.polyval(
                    data.qpos[robot.jnt_qposadr[b]], robot.eq_data[i, :5]
                )
            mujoco.mj_kinematics(robot, data)
            R = data.xmat[base].reshape(3, 3)
            return np.stack(
                [
                    (data.xpos[b] + data.xmat[b].reshape(3, 3) @ v - data.xpos[base]) @ R
                    for b, v in zip(distal, offsets)
                ]
            )

        data.qpos[:] = robot.qpos0
        rest = apply(np.zeros(6))
        a = neutral[side_id] - neutral[side_id].mean(0)
        b = rest - rest.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        d = np.eye(3)
        d[-1, -1] = np.linalg.det(u @ vt)
        rotation = u @ d @ vt
        scale = float(np.sum((a @ rotation) * b) / np.sum(a * a))
        rotations.append(rotation)
        scales.append(scale)
        targets = rest + scale * ((source[:, side_id] - neutral[side_id]) @ rotation)
        source_targets.append(targets)
        last = np.zeros(6)
        for t in range(len(q)):
            data.qpos[:] = q[t]
            if motion["hand_observed"][t, side_id]:
                margin = np.minimum(0.05, 0.05 * (bounds[:, 1] - bounds[:, 0]))
                seed = np.clip(last, bounds[:, 0] + margin, bounds[:, 1] - margin)
                solved = least_squares(
                    lambda x, target=targets[t], previous=last: np.r_[
                        (apply(x) - target).ravel(), 0.002 * (x - previous)
                    ],
                    seed,
                    bounds=(bounds[:, 0], bounds[:, 1]),
                    max_nfev=35,
                    ftol=1e-5,
                    xtol=1e-5,
                    gtol=1e-5,
                )
                last = solved.x
            measured = apply(last)
            errors[t, side_id] = np.linalg.norm(measured - targets[t], axis=1)
            q[t] = data.qpos
        from .temporal import smooth_columns

        raw_errors[:, side_id] = errors[:, side_id]
        if "hand_held" in motion:
            # A global smoother leaks a future release into occluded frames.
            observed = motion["hand_observed"][:, side_id]
            filtered = q[:, addresses].copy()
            edges = np.flatnonzero(np.diff(np.r_[False, observed, False]))
            for start, end in edges.reshape(-1, 2):
                filtered[start:end] = smooth_columns(
                    filtered[start:end], motion["time_s"][start:end]
                )
            for i in np.flatnonzero(motion["hand_held"][:, side_id]):
                filtered[i] = filtered[i - 1]
        else:
            filtered = smooth_columns(q[:, addresses], motion["time_s"])
        filtered = np.clip(filtered, bounds[:, 0], bounds[:, 1])
        for t in range(len(q)):
            data.qpos[:] = q[t]
            measured = apply(filtered[t])
            errors[t, side_id] = np.linalg.norm(measured - targets[t], axis=1)
            q[t] = data.qpos
    np.savez_compressed(
        output,
        qpos=q,
        time_s=motion["time_s"],
        hand_observed=motion["hand_observed"],
        raw_fingertip_error_m=raw_errors,
        fingertip_error_m=errors,
        human_hand_axis_angle=motion["hand_axis_angle"],
        human_fingertips_local=source,
        source_fingertip_targets=np.stack(source_targets, axis=1),
        neutral_fingertips_local=neutral,
        palm_rotation=np.asarray(rotations),
        palm_scale=np.asarray(scales),
        hand_geometry_source=np.array(str(motion.get("hand_model", "mano"))),
        hand_shape_provenance=np.array(
            str(
                motion.get(
                    "hand_shape_provenance",
                    "source_SMPLX_shape"
                    if motion.get("hand_model") == "smplx_native"
                    else "default_MANO_shape_not_observed",
                )
            )
        ),
        retarget_method=np.array("observed_MANO_fingertip_displacement_with_bounds_and_coupling"),
    )
    return q, errors
