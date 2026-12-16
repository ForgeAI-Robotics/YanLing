"""Fit a source-confirmed closed grasp to the actual O6 collision geometry."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

DIGITS = ("thumb", "index", "middle", "ring", "pinky")


def closing_schedule(observed, locked, times, start, opening, detachment, bounds, *, monotonic=False):
    """Hold one O6 target and decay its correction along the observed opening."""
    result = observed.copy()
    result[start:opening] = locked
    stop = min(detachment, len(times) - 1)
    if stop <= opening:
        return result, stop
    u = (times[opening:stop] - times[opening]) / (times[stop] - times[opening])
    blend = u**3 * (10 + u * (-15 + 6 * u))
    if monotonic:
        # A gravity deposit needs unloading, without re-closing or a flick
        # while the object is still touching the fingers.
        corrected = locked + blend[:, None] * (observed[stop] - locked)
    else:
        corrected = observed[opening:stop] + (1 - blend[:, None]) * (locked - observed[opening])
    result[opening:stop] = np.clip(corrected, bounds[:, 0], bounds[:, 1])
    return result, stop


def palm_anatomy(model, data, hand, side):
    """Use the measured O6 flexion direction as the palmar-side normal."""
    import mujoco

    distal = model.body(f"{side}_o6_index_distal").id
    index = model.joint(f"{side}_o6_index_mcp_pitch").id
    shoulders = [model.body(f"{name}_shoulder_pitch_link").id for name in (side, "left" if side == "right" else "right")]
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    jacobian = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacobian, None, distal)
    palm_axis = data.xmat[hand].reshape(3, 3).T @ jacobian[:, model.jnt_dofadr[index]]
    length = np.linalg.norm(palm_axis)
    if length < 1e-7:
        raise ValueError("Undefined palmar axis for the O6 index finger")
    return palm_axis / length, shoulders


def palm_inward_rotations(model, data, hand, side, poses, rotations):
    import mujoco

    palm_axis, shoulders = palm_anatomy(model, data, hand, side)
    angles = []
    medial_directions = []
    for pose, rotation in zip(poses, rotations, strict=True):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        medial = data.xpos[shoulders[1], :2] - data.xpos[shoulders[0], :2]
        medial /= np.linalg.norm(medial)
        flat = (rotation @ palm_axis)[:2]
        yaw = np.arctan2(flat[0] * medial[1] - flat[1] * medial[0], flat @ medial)
        angles.append(yaw - np.clip(yaw, -np.pi / 6, np.pi / 6))
        medial_directions.append(medial.copy())
    # Smooth the angle before applying the same rotation to hand and held object.
    from scipy.ndimage import gaussian_filter1d

    rotation = Rotation.from_euler("z", gaussian_filter1d(np.unwrap(angles), 2.)).as_matrix()
    return rotation, palm_axis, np.asarray(medial_directions)


def target_drop_pose(model, data, pose, address, object_body, region, palms, rotations, opening, end, replay_shift):
    """Align the implied grasped object with the container through detachment."""
    import mujoco

    from ..simulation.goals import alignment_correction, collision_bounds

    clearance = .004
    target = palms.copy()
    shifts = []
    for frame in range(opening, end + 1):
        data.qpos[:] = pose[frame]
        data.qpos[address + 3:address + 7] = Rotation.from_matrix(rotations[frame]).as_quat(scalar_first=True)
        mujoco.mj_kinematics(model, data)
        bounds = collision_bounds(model, data, object_body, region, gravity=model.opt.gravity)
        shift = alignment_correction(*bounds, region, clearance) if bounds is not None else None
        if shift is None:
            raise ValueError("The oriented object footprint does not fit through the destination opening")
        destination = data.xmat[region["destination_body"]].reshape(3, 3)
        gravity = model.opt.gravity @ destination
        # A height correction also shifts the gravity projection for a tilted container.
        shift[:2] += shift[2] * gravity[:2] / gravity[2]
        if replay_shift is not None:
            shift += replay_shift
        shifts.append(destination @ shift)
    lead = min(opening, 12)
    unit = np.linspace(0., 1., lead + 1)
    target[opening - lead:opening + 1] += (unit**3 * (10 + unit * (-15 + 6 * unit)))[:, None] * shifts[0]
    target[opening + 1:end + 1] += shifts[1:]
    return target, float(np.linalg.norm(shifts, axis=1).max(initial=0.))


def fit_closed_grasp(
    model, qpos, times, event, opening_time, *, extended_search=False, palm_supported=False,
    destination=None, medial_until_s=None, replay_release_shift=None,
):
    import mujoco

    from .wrench import grasp_manifold, load_support, object_load

    side = event["effector"].split("_")[0]
    hand = model.body(f"{side}_o6_hand_base_link").id
    motors = [model.joint(f"{side}_o6_{name}").id for name in (
        "thumb_cmc_yaw", "thumb_cmc_pitch", *(f"{digit}_mcp_pitch" for digit in DIGITS[1:]),
    )]
    followers = [
        (model.eq_obj1id[i], model.eq_obj2id[i], model.eq_data[i, :5])
        for i in range(model.neq)
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[i] in motors
    ]
    addresses = model.jnt_qposadr[motors]
    bounds = model.jnt_range[motors]
    object_body = event["target_body"]
    object_joint = int(model.body_jntadr[object_body])
    if object_joint < 0 or model.jnt_type[object_joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Grasp adaptation requires a freely moving object")
    object_address = model.jnt_qposadr[object_joint]
    object_geoms = np.flatnonzero((model.geom_bodyid == object_body) & (model.geom_contype != 0))
    groups = []
    for digit in DIGITS:
        prefix = f"{side}_o6_{digit}_"
        groups.append([
            g for g in np.flatnonzero(model.geom_contype != 0)
            if model.body(model.geom_bodyid[g]).name.startswith(prefix)
        ])
    palm = np.flatnonzero((model.geom_bodyid == hand) & (model.geom_contype != 0))
    if not len(object_geoms) or not all(groups) or not len(palm):
        raise ValueError("The fitted grasp needs a free object and O6 contact geometry")

    start, end = event["start_frame"], event["end_frame"]
    opening = min(end - 1, len(times) - 2, max(start + 1, int(np.searchsorted(times, opening_time))))
    nominal = np.median(qpos[start:opening, addresses], axis=0)
    frame = start
    data = mujoco.MjData(model)
    data.qpos[:] = qpos[frame]
    mujoco.mj_forward(model, data)
    hand_rotation = data.xmat[hand].reshape(3, 3).copy()
    hand_position = data.xpos[hand].copy()
    object_start = data.qpos[object_address:object_address + 3].copy()
    original_rotation = Rotation.from_quat(data.qpos[object_address + 3:object_address + 7], scalar_first=True)
    contact_pairs = [[(g, obj) for g in group for obj in object_geoms] for group in [*groups, palm]]
    flat_pairs = [pair for group in contact_pairs for pair in group]
    starts = np.r_[0, np.cumsum([len(group) for group in contact_pairs])[:-1]]
    endpoints = np.zeros((len(flat_pairs), 6))
    convex = {}
    for geom in {g for pair in flat_pairs for g in pair}:
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]].astype(float)
            hull = ConvexHull(vertices)
            normals = np.unique(np.round(hull.equations[:, :3], 7), axis=0)
            if len(normals) > 48:
                selected = [0]
                similarity = normals @ normals[0]
                for _ in range(47):
                    index = int(similarity.argmin())
                    selected.append(index)
                    similarity = np.maximum(similarity, normals @ normals[index])
                normals = normals[selected]
            convex[geom] = (vertices[hull.vertices], normals)

    def fingers(pose, values):
        pose[addresses] = values
        for follower, driver, coefficients in followers:
            pose[model.jnt_qposadr[follower]] = np.polynomial.polynomial.polyval(
                pose[model.jnt_qposadr[driver]], coefficients,
            )

    def distances(values):
        fingers(data.qpos, values[:6])
        data.qpos[object_address:object_address + 3] = object_start + hand_rotation @ values[6:9]
        attitude = original_rotation * Rotation.from_rotvec(values[9:12])
        data.qpos[object_address + 3:object_address + 7] = attitude.as_quat(scalar_first=True)
        mujoco.mj_fwdPosition(model, data)
        endpoints.fill(0.)
        distances = np.array([
            mujoco.mj_geomDistance(model, data, first, second, 0.14, points)
            for (first, second), points in zip(flat_pairs, endpoints, strict=True)
        ])
        # MuJoCo can return an unsigned zero for intersecting convex meshes.
        # Prefer the narrow-phase manifold, then estimate the signed gap
        # along the hull-face normals as in WholeBody's grasp geometry.
        for pair_id in np.flatnonzero(np.abs(distances) < 1e-8):
            first, second = flat_pairs[pair_id]
            manifold = [c for c in data.contact[:data.ncon]
                        if (c.geom1, c.geom2) in ((first, second), (second, first))]
            if manifold:
                contact = min(manifold, key=lambda c: c.dist)
                direction = contact.frame[:3] * (1 if contact.geom1 == first else -1)
                distances[pair_id] = contact.dist
                endpoints[pair_id, 3:] = direction * contact.dist
                endpoints[pair_id, :3] = 0.
            elif first in convex and second in convex:
                a, na = convex[first]
                b, nb = convex[second]
                ra = data.geom_xmat[first].reshape(3, 3)
                rb = data.geom_xmat[second].reshape(3, 3)
                axes = np.r_[na @ ra.T, nb @ rb.T]
                ap = (a @ ra.T + data.geom_xpos[first]) @ axes.T
                bp = (b @ rb.T + data.geom_xpos[second]) @ axes.T
                forward = bp.min(0) - ap.max(0)
                backward = ap.min(0) - bp.max(0)
                axis = int(np.maximum(forward, backward).argmax())
                gap = max(forward[axis], backward[axis])
                distances[pair_id] = gap
                endpoints[pair_id, :3] = 0.
                endpoints[pair_id, 3:] = axes[axis] * gap * (1 if forward[axis] >= backward[axis] else -1)
        nearest = np.array([
            index + segment.argmin() for index, segment in
            zip(starts, np.split(distances, starts[1:]), strict=True)
        ])
        gap = distances[nearest]
        vectors = endpoints[nearest, 3:] - endpoints[nearest, :3]
        normals = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
        normals *= np.sign(gap[:, None])
        return distances, gap, normals[1:5] @ normals[[0, 5]].T

    def residual(values, preload):
        all_distances, nearest, opposition = distances(values)
        # Fit the closest two long fingers on the opposite side of the
        # source-supported anchor. The remaining fingers can also make contact.
        order = np.argsort(nearest[1:5])
        long_fingers = nearest[1:5][order]
        anchor = 5 if palm_supported else 0
        support = 0 if palm_supported else 5
        primary = np.r_[nearest[anchor], long_fingers[:2]]
        return np.r_[
            5 * (primary + preload),
            0.8 * np.maximum(long_fingers[2:] - 0.001, 0.),
            0.65 * np.maximum(nearest[support] - 0.0005, 0.) if palm_supported
            else 0.65 * (nearest[support] - 0.0005),
            0.007 * np.maximum(opposition[order[:2], int(palm_supported)] + 0.65, 0.),
            8 * np.minimum(
                all_distances + (max(0.0025, preload + .0006) if extended_search else .0025), 0.,
            ),
            0.002 * (values[:6] - nominal),
            0.25 * values[6:9],
            0.010 * values[9:12],
        ]

    span = (1.2 if extended_search else 1.0) * np.array([.045, .045, .045, .7, .7, .7])
    lower, upper = np.r_[bounds[:, 0], -span], np.r_[bounds[:, 1], span]
    seeds = [np.r_[nominal, np.zeros(6)]]
    for angle in (-0.32, 0.32):
        for axis in np.eye(3):
            seeds.append(np.r_[nominal, np.zeros(3), angle * axis])
    free_dof = int(model.jnt_dofadr[object_joint])
    free_pos = slice(object_address, object_address + 7)
    free_vel = slice(free_dof, free_dof + 6)
    hold_frames = np.unique(np.linspace(start, opening - 1, 9, dtype=int))
    required, load_scale = object_load(model, object_body, qpos[:, free_pos], times)

    def screen(values, *, moving_load=False):
        distances(values)
        initial = data.qpos.copy()
        initial_rotation = data.xmat[object_body].reshape(3, 3).copy()
        mass_gravity = model.body_mass[object_body] * model.opt.gravity
        data.qvel[:] = 0.
        data.qacc_warmstart[:] = 0.
        data.time = 0.
        maximum = 0.
        duration = times[opening] - times[start] if moving_load else (1.10 if extended_search else 0.32)
        for _ in range(round(duration / model.opt.timestep)):
            body_q = data.qpos[free_pos].copy()
            body_v = data.qvel[free_vel].copy()
            data.qpos[:] = initial
            data.qpos[free_pos] = body_q
            data.qvel[:] = 0.
            data.qvel[free_vel] = body_v
            if moving_load:
                sample = min(opening - 1, np.searchsorted(times, times[start] + data.time, side="right") - 1)
                load = required[sample].reshape(2, 3) @ initial_rotation.T
                data.xfrc_applied[object_body, :3] = -load[0] - mass_gravity
                data.xfrc_applied[object_body, 3:] = -load[1]
            mujoco.mj_step(model, data)
            displacement = np.linalg.norm(data.qpos[object_address:object_address + 3]
                                          - initial[object_address:object_address + 3])
            maximum = max(maximum, float(displacement))
            if maximum > 0.045:
                break
        data.qpos[:] = qpos[frame]
        data.qvel[:] = 0.
        data.xfrc_applied[object_body] = 0.
        return maximum

    preloads = (
        (0.0022, 0.0016, 0.0022, 0.0028, 0.0016, 0.0022, 0.0028) if extended_search
        else (0.0016, 0.0012, 0.0018, 0.0022, 0.0012, 0.0018, 0.0022)
    )
    fitted = [
        least_squares(residual, seed.clip(lower + 1e-5, upper - 1e-5),
                      bounds=(lower, upper), args=(preload,), diff_step=0.001, max_nfev=55, ftol=1e-5)
        for seed, preload in zip(seeds, preloads, strict=True)
    ]
    scored = []
    for candidate in fitted:
        distances(candidate.x)
        points, normals, friction, _, _ = grasp_manifold(model, data, object_body, side)
        support = load_support(points, normals, .7 * friction, required[hold_frames], load_scale)
        deficit = max(sample[0] for sample in support)
        gravity_drift = screen(candidate.x)
        moving_drift = screen(candidate.x, moving_load=True) if gravity_drift <= .006 else gravity_drift
        scored.append((gravity_drift, moving_drift, deficit, candidate, support, len(points)))
    drift, moving_drift, deficit, best, support, contact_count = min(
        scored, key=lambda item: (item[0] > .006, item[2] > .05,
                                  item[0] + .02 * item[2] + 3 * item[3].cost),
    )

    result = qpos.copy()
    schedule, release_end = closing_schedule(
        qpos[:, addresses], best.x[:6], times, start, opening, end, bounds,
        monotonic=replay_release_shift is not None,
    )
    for t in range(start, release_end):
        fingers(result[t], schedule[t])
    _, before, _ = distances(seeds[0])
    all_after, after, opposition = distances(best.x)
    offset = hand_rotation.T @ (object_start - hand_position) + best.x[6:9]
    object_in_hand = hand_rotation.T @ (original_rotation * Rotation.from_rotvec(best.x[9:])).as_matrix()
    body_pose = qpos[:, object_address:object_address + 7]
    object_rotations = Rotation.from_quat(body_pose[:, 3:7], scalar_first=True).as_matrix()
    hand_rotations = object_rotations @ object_in_hand.T
    hand_positions = body_pose[:, :3] - hand_rotations @ offset

    release_frame = min(end, len(times) - 1)
    drop = None
    if destination is not None:
        from ..simulation.goals import box_container

        drop = box_container(model, destination)
    inward_cosine = None
    if medial_until_s is not None:
        adjustments, palm_axis, medial = palm_inward_rotations(
            model, data, hand, side, qpos[:release_frame + 1], hand_rotations[:release_frame + 1]
        )
        carry_rotvec = Rotation.from_matrix(adjustments).as_rotvec()
        arrival = max(times[opening], medial_until_s + 1e-6)
        phase = np.clip((times[:release_frame + 1] - medial_until_s) / (arrival - medial_until_s), 0., 1.)
        blend = phase**3 * (10 + phase * (-15 + 6 * phase))
        adjustments = Rotation.from_rotvec(carry_rotvec * (1 - blend[:, None])).as_matrix()
        adjusted = slice(None, release_frame + 1)
        hand_rotations[adjusted] = adjustments @ hand_rotations[adjusted]
        object_rotations[adjusted] = adjustments @ object_rotations[adjusted]
        hand_positions[adjusted] = body_pose[adjusted, :3] - hand_rotations[adjusted] @ offset
        carrying = times[adjusted] <= medial_until_s
        cosine = np.einsum("ij,ij->i", (hand_rotations[adjusted] @ palm_axis)[:, :2], medial)
        inward_cosine = float(cosine[carrying].min())
    translation = None
    if drop is not None:
        # Keep the grasp registration through finger opening. The object frame
        # in qpos remains the source observation, including all free-flight frames.
        hand_positions, translation = target_drop_pose(
            model, data, qpos, object_address, object_body, drop, hand_positions,
            object_rotations, opening, release_frame, replay_release_shift,
        )
    else:
        release_frame = opening

    # Smoothly return to the observed wrist after the deposit anchor.
    release_frames = np.arange(release_frame, len(times))
    source_positions, source_rotations = [], []
    for t in release_frames:
        data.qpos[:] = qpos[t]
        mujoco.mj_fwdPosition(model, data)
        source_positions.append(data.xpos[hand].copy())
        source_rotations.append(data.xmat[hand].reshape(3, 3).copy())
    duration = max(.18, times[release_end] - times[opening])
    phase = np.clip((times[release_frames] - times[release_frame]) / duration, 0., 1.)
    weight = 1 - phase**3 * (10 + phase * (-15 + 6 * phase))
    correction = Rotation.from_matrix(hand_rotations[release_frame] @ source_rotations[0].T).as_rotvec()
    hand_positions[release_frames] = np.asarray(source_positions) + (
        weight[:, None] * (hand_positions[release_frame] - source_positions[0])
    )
    hand_rotations[release_frames] = Rotation.from_rotvec(weight[:, None] * correction).as_matrix() @ source_rotations
    target = {
        "body": hand,
        "position": hand_positions,
        "rotation": hand_rotations,
        "deposit_anchor_frame": release_frame if drop is not None else None,
    }
    report = {
        "effector": event["effector"],
        "opening_frame": opening,
        "detachment_frame": end,
        "medial_palm_target_min_cosine": inward_cosine,
        "deposit_max_correction_m": translation,
        "minimum_distances_before_m": dict(zip((*DIGITS, "palm"), before.tolist(), strict=True)),
        "minimum_distances_after_m": dict(zip((*DIGITS, "palm"), after.tolist(), strict=True)),
        "worst_nominal_overlap_m": float(max(0., -all_after.min())),
        "static_hold_peak_displacement_m": drift,
        "static_screen_passed": bool(drift <= .006),
        "static_probe_duration_s": 1.10 if extended_search else 0.32,
        "static_seed_displacements_m": [item[0] for item in scored],
        "moving_load_proxy_peak_displacement_m": moving_drift if drift <= .006 else None,
        "seed_moving_load_proxy_displacements_m": [
            item[1] if item[0] <= .006 else None for item in scored
        ],
        "wrench_support": {
            "contact_points": contact_count,
            "friction_factor": .7,
            "maximum_normalized_deficit": deficit,
            "seed_maximum_normalized_deficits": [item[1] for item in scored],
            "frames": [
                {"frame": int(t), "normalized_deficit": missing, "compression_n": force}
                for t, (missing, force) in zip(hold_frames, support, strict=True)
            ],
        },
        "opening_target_frame": release_end,
        "primary_contact_region": "palm" if palm_supported else "thumb",
        "thumb_opposition_dot_products": dict(zip(DIGITS[1:], opposition[:, 0].tolist(), strict=True)),
        "palm_opposition_dot_products": dict(zip(DIGITS[1:], opposition[:, 1].tolist(), strict=True)),
        "closed_motor_targets_rad": dict(zip((model.joint(i).name for i in motors), best.x[:6].tolist(), strict=True)),
        "object_in_palm_m": offset.tolist(),
        "object_in_palm_rotation": object_in_hand.tolist(),
    }
    return result, target, report
