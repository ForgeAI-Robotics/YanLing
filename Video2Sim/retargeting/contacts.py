"""Task-independent hand/foot contact transfer and bounded local refinement."""

import numpy as np

EFFECTORS = {
    "left_knee": ("left_knee_link", np.array([0.025, 0.0, 0.0])),
    "right_knee": ("right_knee_link", np.array([0.025, 0.0, 0.0])),
    "left_elbow": ("left_elbow_link", np.zeros(3)),
    "right_elbow": ("right_elbow_link", np.zeros(3)),
    "pelvis": ("pelvis", np.zeros(3)),
    "torso": ("torso_link", np.array([0.0, 0.0, 0.15])),
    "left_hand": ("left_o6_hand_base_link", np.array([0.0, 0.0, 0.025])),
    "right_hand": ("right_o6_hand_base_link", np.array([0.0, 0.0, 0.025])),
    "left_foot": ("left_ankle_roll_link", np.array([0.09, 0.0, -0.035])),
    "right_foot": ("right_ankle_roll_link", np.array([0.09, 0.0, -0.035])),
}


def surface_point(model, data, geom, point):
    import mujoco

    R = data.geom_xmat[geom].reshape(3, 3)
    local = R.T @ (point - data.geom_xpos[geom])
    s = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        closest = np.clip(local, -s, s)
        if (abs(local) < s).all():
            axis = np.argmin(s - abs(local))
            closest[axis] = s[axis] * (1 if local[axis] >= 0 else -1)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        closest = local / max(np.linalg.norm(local), 1e-8) * s[0]
    elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        closest = local.copy()
        radius = np.linalg.norm(local[:2])
        closest[:2] *= min(1.0, s[0] / max(radius, 1e-8))
        closest[2] = np.clip(local[2], -s[1], s[1])
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        from trimesh.triangles import closest_point

        m = model.geom_dataid[geom]
        vertex_start, vertex_count = model.mesh_vertadr[m], model.mesh_vertnum[m]
        face_start, face_count = model.mesh_faceadr[m], model.mesh_facenum[m]
        vertices = model.mesh_vert[vertex_start : vertex_start + vertex_count]
        faces = model.mesh_face[face_start : face_start + face_count]
        triangles = vertices[faces]
        points = closest_point(triangles, np.broadcast_to(local, (face_count, 3)))
        closest = points[np.argmin(np.sum((points - local) ** 2, axis=1))]
    else:
        return None
    world = R @ closest + data.geom_xpos[geom]
    return world, float(np.linalg.norm(point - world))


def infer_native(
    source_model,
    states,
    human_joints,
    times,
    target_model,
    scale,
    ground,
    threshold=0.04,
    hand_observed=None,
):
    import mujoco

    data = mujoco.MjData(source_model)
    probes = {
        "left_hand": human_joints[:, [20, 25, 28, 31]].mean(1),
        "right_hand": human_joints[:, [21, 40, 43, 46]].mean(1),
        "left_knee": human_joints[:, 4],
        "right_knee": human_joints[:, 5],
        "left_elbow": human_joints[:, 18],
        "right_elbow": human_joints[:, 19],
        "pelvis": human_joints[:, 0],
        "torso": human_joints[:, 9],
        "left_foot": human_joints[:, 10],
        "right_foot": human_joints[:, 11],
    }
    events = []
    dt = float(np.median(np.diff(times)))
    for effector, points in probes.items():
        entries = []
        for frame, point in enumerate(points):
            if (
                hand_observed is not None
                and effector.endswith("_hand")
                and not hand_observed[frame, int(effector.startswith("right"))]
            ):
                entries.append(None)
                continue
            data.qpos[:] = states[frame]
            mujoco.mj_forward(source_model, data)
            best = None
            for g in range(source_model.ngeom):
                if source_model.geom_bodyid[g] == 0:
                    continue
                item = surface_point(source_model, data, g, point)
                if item is not None and (best is None or item[1] < best[0]):
                    best = (item[1], g, item[0])
            if best is not None and best[0] < threshold:
                _, g, p = best
                name = source_model.geom(g).name
                try:
                    target_geom = target_model.geom(
                        name if source_model is target_model else "object_" + name
                    ).id
                except KeyError:
                    entries.append(None)
                    continue
                bid = source_model.geom_bodyid[g]
                local = data.xmat[bid].reshape(3, 3).T @ (p - data.xpos[bid])
                normal = None
                if effector.endswith("_hand"):
                    direction = point - p
                    if direction @ (p - data.geom_xpos[g]) < 0:
                        direction *= -1
                    length = np.linalg.norm(direction)
                    if length > 1e-7:
                        normal = data.xmat[bid].reshape(3, 3).T @ (direction / length)
                entries.append((int(target_model.geom_bodyid[target_geom]), local * scale, normal))
            elif effector.endswith("foot") and abs(point[2] - ground) < threshold:
                entries.append((0, np.array([point[0] * scale, point[1] * scale, 0.0]), None))
            else:
                entries.append(None)
        start = 0
        while start < len(entries):
            if entries[start] is None:
                start += 1
                continue
            body = entries[start][0]
            end = start + 1
            while end < len(entries) and entries[end] is not None and entries[end][0] == body:
                end += 1
            if (end - start) * dt >= 0.1:
                normals = [entry[2] for entry in entries[start:end] if entry[2] is not None]
                normal = np.median(normals, axis=0) if normals else None
                if normal is not None:
                    length = np.linalg.norm(normal)
                    normal = (normal / length).tolist() if length > 1e-7 else None
                events.append(
                    {
                        "effector": effector,
                        "target_body": body,
                        "start_frame": start,
                        "end_frame": end,
                        "point_local_m": np.median(
                            [v[1] for v in entries[start:end]], axis=0
                        ).tolist(),
                        "surface_normal_local": normal,
                        "confidence": 0.7,
                        "source": "geometry_proximity_in_source_animation",
                        "surface_offset_m": 0.008 if effector.endswith("foot") else 0.018,
                    }
                )
            start = end
    return events


def from_proposal(spec, times, model, scale, ground=0.0, minimum_confidence=0.7):
    import mujoco

    events = []
    for c in spec.get("contacts", []):
        if c.get("status") == "uncertain" or c["confidence"] < minimum_confidence:
            continue
        body = (
            0
            if c["object"] == "ground"
            else model.body("object_" + c["object"] + "_" + c["part"]).id
        )
        point = np.array(c["point_local_m"]) * scale
        if body:
            axes = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, model.body(body).name + "_source_axes")
            if axes >= 0:
                matrix = np.empty(9)
                mujoco.mju_quat2Mat(matrix, model.site_quat[axes])
                point = matrix.reshape(3, 3) @ point
        if not body:
            point[2] -= ground * scale
        events.append(
            {
                "effector": c["effector"],
                "target_body": int(body),
                "start_frame": int(np.searchsorted(times, c["start_s"])),
                "end_frame": int(np.searchsorted(times, c["end_s"], side="right")),
                "point_local_m": point.tolist(),
                "event_id": c.get("event_id"),
                "kind": c.get("kind", "touch"),
                "status": c.get("status", "inferred"),
                "confidence": c["confidence"],
                "source": "director_estimate_not_measured_contact",
                "image_anchor": c.get("image_anchor"),
                "surface_offset_m": 0.008 if c["effector"].endswith("foot") else 0.018,
            }
        )
    return events


def contact_target(data, event, use_sole_targets=False):
    point = np.asarray(event["point_local_m"], dtype=float)
    normal = np.array([0.0, 0.0, 1.0])
    body = event["target_body"]
    if body:
        rotation = data.xmat[body].reshape(3, 3)
        point = data.xpos[body] + rotation @ point
        surface = event.get("surface_normal_local")
        if event.get("kind") in ("grasp", "touch") and surface is not None:
            normal = rotation @ np.asarray(surface)
    offset = (
        -0.002
        if use_sole_targets and event.get("kind") == "press" and event["effector"].endswith("_foot")
        else event["surface_offset_m"]
    )
    return point + normal * offset


def effector_point(model, data, event, sole):
    name, offset = EFFECTORS[event["effector"]]
    body = model.body(name).id
    rotate = data.xmat[body].reshape(3, 3)
    if event.get("kind") == "press" and body in sole:
        points = data.geom_xpos[sole[body]].copy()
        points[:, 2] -= model.geom_size[sole[body], 0]
        return body, points.mean(axis=0)
    return body, data.xpos[body] + rotate @ offset


def _contact_boxes(model, events):
    """Locate the actual working surface of each native pressing mechanism."""
    import mujoco

    result = {}
    for event in events:
        body = event["target_body"]
        if body <= 0 or event.get("kind") != "press":
            continue
        for geom in np.flatnonzero(model.geom_bodyid == body):
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX and (
                model.geom_contype[geom] or model.geom_conaffinity[geom]
            ):
                result[body] = int(geom)
                break
    return result


def _press_surface(model, data, event, boxes):
    geom = boxes.get(event["target_body"])
    if geom is None:
        return contact_target(data, event, True)
    rotation = data.geom_xmat[geom].reshape(3, 3)
    point = contact_target(data, event, True)
    size = model.geom_size[geom]
    local = (point - data.geom_xpos[geom]) @ rotation
    local[:2] = np.clip(local[:2], -size[:2], size[:2])
    local[2] = size[2] - 0.0015
    return data.geom_xpos[geom] + rotation @ local


def _grasp_pairs(model, events):
    result = {}
    for event in events:
        side, _, kind = event["effector"].partition("_")
        if kind != "hand" or event.get("kind") != "grasp" or event["target_body"] <= 0:
            continue
        obj = [
            int(g)
            for g in np.flatnonzero(
                (model.geom_bodyid == event["target_body"]) & (model.geom_contype != 0)
            )
        ]
        groups = [[], []]
        for g in np.flatnonzero(model.geom_contype != 0):
            name = model.body(model.geom_bodyid[g]).name
            if not name.startswith(side + "_o6_") or not name.endswith("_distal"):
                continue
            groups["thumb" not in name].append(int(g))
        if obj and all(groups):
            result[id(event)] = [[(g, target) for g in group for target in obj] for group in groups]
    return result


def refine(
    model,
    qpos,
    times,
    events,
    robot_nq,
    iterations=30,
    collision_weight=2.0,
    contact_weight=1.0,
    pose_weight=0.2,
    wrist_targets=None,
    source_wrist_weight=0.0,
    use_sole_targets=False,
    use_grasp_surface_targets=False,
    fitted_grasp=None,
    release_waypoints=(),
    calibrate_contacts=False,
    bound_reference=False,
):
    import mujoco
    from scipy.spatial.transform import Rotation

    data = mujoco.MjData(model)
    sole = {}
    for side in ("left_foot", "right_foot") if use_sole_targets else ():
        try:
            foot = model.body(EFFECTORS[side][0]).id
        except KeyError:
            continue
        pads = np.flatnonzero(
            (model.geom_bodyid == foot)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
        if len(pads):
            foremost = model.geom_pos[pads, 0]
            sole[foot] = pads[foremost >= foremost.max() - 0.025]
    from .registration import align_mobile, surface_audit

    registration = {}
    if calibrate_contacts and bound_reference and fitted_grasp is None:
        qpos, registration = align_mobile(model, qpos, events)
    q = qpos.copy()
    robot_joints = [j for j in range(model.njnt) if model.jnt_qposadr[j] < robot_nq]
    scalar = [
        j
        for j in robot_joints
        if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        and "_o6_" not in model.joint(j).name
    ]
    dofs = np.r_[np.arange(6), model.jnt_dofadr[scalar]]
    addresses = model.jnt_qposadr[scalar]
    arm_columns = {
        side: np.asarray(
            [
                i + 6
                for i, joint in enumerate(scalar)
                if model.joint(joint).name.startswith(
                    (side + "_shoulder_", side + "_elbow_", side + "_wrist_")
                )
            ],
            dtype=int,
        )
        for side in ("left", "right")
    }

    def wrist_jacobian(full, side):
        row = np.zeros((3, len(dofs)), dtype=full.dtype)
        columns = arm_columns[side]
        row[:, columns] = full[:, dofs[columns]]
        return row

    residuals = []
    active_count = []
    jac = np.zeros((3, model.nv))
    jacrot = np.zeros_like(jac)
    jac_other = np.zeros_like(jac)
    # Precompute object-space targets from the prescribed object timeline. Outside
    # a contact interval, freeze its endpoint: do not chase a falling released object.
    boxes = _contact_boxes(model, events) if use_sole_targets else {}
    grasp_pairs = (
        _grasp_pairs(model, events) if use_grasp_surface_targets and fitted_grasp is None else {}
    )
    fromto = np.zeros(6)
    target_tracks = {id(e): [] for e in events}
    for frame in range(len(q)):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        for event in events:
            target_tracks[id(event)].append(
                _press_surface(model, data, event, boxes)
                if event.get("kind") == "press" and boxes
                else contact_target(data, event, use_sole_targets)
            )
    target_tracks = {key: np.asarray(value) for key, value in target_tracks.items()}
    dt = float(np.median(np.diff(times)))
    transition_frames = max(1, round(0.2 / dt))
    for frame in range(len(q)):
        active = [
            e
            for e in events
            if e["confidence"] >= 0.5
            and e["start_frame"] - transition_frames <= frame < e["end_frame"] + transition_frames
        ]
        data.qpos[:] = q[frame]
        for _ in range(iterations):
            mujoco.mj_forward(model, data)
            A = []
            b = []
            for event in active:
                body, actual = effector_point(model, data, event, sole)
                anchor = int(
                    np.clip(
                        frame, max(0, event["start_frame"]), min(len(q) - 1, event["end_frame"] - 1)
                    )
                )
                target = target_tracks[id(event)][anchor]
                mujoco.mj_jac(model, data, jac, jacrot, actual, body)
                # Fade contact constraints at phase boundaries instead of a hard IK switch.
                outside = max(event["start_frame"] - frame, frame - event["end_frame"] + 1, 0)
                phase = max(0.0, 1.0 - outside / transition_frames)
                weight = contact_weight * (phase * phase * (3 - 2 * phase))
                if event.get("kind") == "press" and event["target_body"] in boxes:
                    # Keep both toe pads above the plate while maintaining normal load.
                    plate = boxes[event["target_body"]]
                    normal = data.geom_xmat[plate].reshape(3, 3)[:, 2]
                    if body in sole:
                        for pad in sole[body]:
                            position = data.geom_xpos[pad]
                            distance = normal @ (position - target) - model.geom_size[pad, 0]
                            mujoco.mj_jac(model, data, jac_other, jacrot, position, body)
                            A.append((5 * weight * (normal @ jac_other[:, dofs]))[None])
                            b.append(np.array([-5 * weight * distance]))
                    weight *= 3
                if fitted_grasp is not None and event is fitted_grasp["event"]:
                    palm = fitted_grasp["body"]
                    desired = fitted_grasp["position"][frame]
                    target_rotation = fitted_grasp["rotation"][frame]
                    rotation = data.xmat[palm].reshape(3, 3)
                    angle_error = Rotation.from_matrix(target_rotation @ rotation.T).as_rotvec()
                    mujoco.mj_jacBody(model, data, jac, jacrot, palm)
                    side = event["effector"].split("_")[0]
                    anchor_frame = fitted_grasp.get("deposit_anchor_frame")
                    if anchor_frame is not None and frame <= anchor_frame:
                        phase = max(phase, 1.0)
                    fit_weight = 10 * contact_weight * phase
                    A.extend(
                        (
                            fit_weight * jac[:, dofs],
                            0.16 * fit_weight * wrist_jacobian(jacrot, side),
                        )
                    )
                    b.extend(
                        (fit_weight * (desired - data.xpos[palm]), 0.16 * fit_weight * angle_error)
                    )
                    continue
                pairs = grasp_pairs.get(id(event))
                if pairs and outside == 0:
                    for group in pairs:
                        best = None
                        for hand_geom, object_geom in group:
                            distance = mujoco.mj_geomDistance(
                                model, data, hand_geom, object_geom, 0.09, fromto
                            )
                            if not 1e-6 < abs(distance) < 0.09:
                                continue
                            if best is not None and distance >= best[0]:
                                continue
                            best = distance, hand_geom, fromto.copy()
                        if best is None:
                            continue
                        distance, hand_geom, endpoints = best
                        direction = (endpoints[:3] - endpoints[3:]) / distance
                        if not np.isclose(np.linalg.norm(direction), 1.0, atol=0.1):
                            continue
                        mujoco.mj_jac(
                            model,
                            data,
                            jac_other,
                            jacrot,
                            endpoints[:3],
                            model.geom_bodyid[hand_geom],
                        )
                        side = event["effector"].split("_")[0]
                        A.append(weight * (direction @ wrist_jacobian(jac_other, side))[None])
                        b.append(np.array([weight * (-0.001 - distance)]))
                    weight *= 0.50
                A.append(weight * jac[:, dofs])
                b.append(weight * (target - actual))
            if wrist_targets is not None and source_wrist_weight > 0:
                contacting = {event["effector"] for event in active}
                for idx, side in enumerate(("left", "right")):
                    if side + "_hand" in contacting:
                        continue
                    wrist = model.body(side + "_wrist_yaw_link").id
                    mujoco.mj_jacBody(model, data, jac, jacrot, wrist)
                    A.append(source_wrist_weight * wrist_jacobian(jac, side))
                    b.append(source_wrist_weight * (wrist_targets[frame, idx] - data.xpos[wrist]))
            for side, palm, goals in release_waypoints:
                if frame in goals:
                    target, weight = goals[frame]
                    mujoco.mj_jacBody(model, data, jac, jacrot, palm)
                    A.append(1.6 * weight * wrist_jacobian(jac, side))
                    b.append(1.6 * weight * (target - data.xpos[palm]))
            # Resolve detected robot collisions through signed-distance Jacobians.
            # Object/object contacts cannot be repaired by moving the robot.
            for contact in data.contact[: data.ncon]:
                if contact.dist >= -0.002:
                    continue
                first, second = model.geom_bodyid[contact.geom]
                names = [model.body(i).name or "" for i in (first, second)]
                if all(i == 0 or n.startswith("object_") for i, n in zip((first, second), names)):
                    continue
                mujoco.mj_jac(model, data, jac, jacrot, contact.pos, first)
                mujoco.mj_jac(model, data, jac_other, jacrot, contact.pos, second)
                row = contact.frame[:3] @ (jac_other[:, dofs] - jac[:, dofs])
                if np.linalg.norm(row) > 1e-7:
                    A.append(collision_weight * row[None])
                    b.append(np.array([collision_weight * (-contact.dist + 0.001)]))
            # Pose prior and small updates retain UMR's full-body solution.
            delta = np.zeros(model.nv)
            mujoco.mj_differentiatePos(model, delta, 1.0, data.qpos, qpos[frame])
            A.append(pose_weight * np.eye(len(dofs)))
            b.append(pose_weight * delta[dofs])
            if frame:
                temporal = np.zeros(model.nv)
                mujoco.mj_differentiatePos(model, temporal, 1.0, data.qpos, q[frame - 1])
                A.append(0.05 * np.eye(len(dofs)))
                b.append(0.05 * temporal[dofs])
            update = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0]
            if np.linalg.norm(update) < 1e-4:
                break
            velocity = np.zeros(model.nv)
            velocity[dofs] = np.clip(update, -0.04, 0.04)
            mujoco.mj_integratePos(model, data.qpos, velocity, 1.0)
            data.qpos[addresses] = np.clip(
                data.qpos[addresses], model.jnt_range[scalar, 0], model.jnt_range[scalar, 1]
            )
            data.qpos[:3] = np.clip(data.qpos[:3], qpos[frame, :3] - 0.12, qpos[frame, :3] + 0.12)
        q[frame] = data.qpos
    # The per-frame contact solve can introduce branch changes even when UMR is smooth.
    # Regularize the complete robot trajectory, then audit the actual filtered output.
    from .temporal import smooth_robot

    q = smooth_robot(model, q, times, robot_nq)
    # Restore the incoming hand targets before any explicit O6 contact adjustment.
    fingers = [model.jnt_qposadr[j] for j in range(model.njnt) if "_o6_" in model.joint(j).name]
    q[:, fingers] = qpos[:, fingers]
    from .clearance import project_idle_arms

    calibration = []
    if calibrate_contacts:
        from .calibration import calibrate
        protected = fitted_grasp["event"]["effector"] if fitted_grasp else None
        q, calibration = calibrate(model, q, times, events, protected=protected)
    if bound_reference:
        from .calibration import contact_tracks
        from .reference_fit import refine_reference

        # Never alter the separately fitted O6 closure or its source opening.
        if fitted_grasp is None and len(times) > 2:
            q = refine_reference(
                model, q, 1.0 / np.median(np.diff(times)),
                grips=contact_tracks(calibration, len(q)),
            )
    q, clearance = project_idle_arms(model, q, times, events)
    support_fit = None
    if bound_reference and len(times) >= 4 and model.body("pelvis").id > 0:
        from .stabilize import fit_supported

        q, support_fit = fit_supported(model, q, times, events)
    residuals, active_count = [], []
    for frame in range(len(q)):
        data.qpos[:] = q[frame]
        mujoco.mj_forward(model, data)
        active = [
            e
            for e in events
            if e["confidence"] >= 0.5 and e["start_frame"] <= frame < e["end_frame"]
        ]
        errors = []
        for e in active:
            if fitted_grasp is not None and e is fitted_grasp["event"]:
                errors.append(
                    float(
                        np.linalg.norm(
                            data.xpos[fitted_grasp["body"]] - fitted_grasp["position"][frame],
                        )
                    )
                )
                continue
            _, point = effector_point(model, data, e, sole)
            target = (
                _press_surface(model, data, e, boxes)
                if e.get("kind") == "press" and boxes
                else contact_target(data, e, use_sole_targets)
            )
            errors.append(float(np.linalg.norm(point - target)))
        residuals.append(max(errors, default=0.0))
        active_count.append(len(active))
    return q, {
        "contact_events": len(events),
        "active_frames": int(np.count_nonzero(active_count)),
        "max_contact_residual_m": float(max(residuals, default=0)),
        "contact_residual_m_by_frame": residuals,
        "idle_arm_clearance": clearance,
        "contact_calibration": calibration,
        "mobile_registration": registration,
        "post_support_surface_audit": surface_audit(model, q, calibration),
        "support_fit": support_fit,
        "method": "bounded contact refinement with transition ramps and whole-trajectory regularization; no dynamic balance guarantee",
    }


def bind_image_anchors(
    model, poses, times, events, camera, source_times, image_size, scale, ground
):
    """Back-project a visible contact on its declared collision surface in the source scene."""
    import mujoco

    data = mujoco.MjData(model)
    failed = []
    rotations, shifts, intrinsics = camera
    for event in events:
        observation = event.get("image_anchor")
        part = event["target_body"]
        if not observation or not part:
            continue
        time = observation["time_s"]
        index = int(np.argmin(np.abs(source_times - time)))
        uv = np.asarray(observation["uv_normalized"]) * image_size
        ray = rotations[index].T @ np.linalg.solve(intrinsics[index], np.r_[uv, 1.0])
        ray /= np.linalg.norm(ray)
        eye = -scale * rotations[index].T @ shifts[index]
        eye[2] -= scale * ground
        data.qpos[:] = poses[np.argmin(np.abs(times - time))]
        mujoco.mj_fwdPosition(model, data)
        distances = []
        meshes = []
        geometries = np.flatnonzero((model.geom_bodyid == part) & (model.geom_contype != 0))
        if len(geometries) > 1:
            from .contact_regions import surface_id

            # Back-project into the visible surface, including concavities left
            # unresolved by the collision approximation. Preserve other assemblies.
            try:
                geometries = [surface_id(model, part)]
            except ValueError:
                pass
        for geom in geometries:
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                meshes.append(int(geom))
                distance = mujoco.mj_rayMesh(model, data, int(geom), eye, ray)
                if distance >= 0:
                    distances.append(distance)
                continue
            if model.geom_type[geom] not in (
                mujoco.mjtGeom.mjGEOM_BOX,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
            ):
                continue
            distance = mujoco.mju_rayGeom(
                data.geom_xpos[geom],
                data.geom_xmat[geom],
                model.geom_size[geom],
                eye,
                ray,
                model.geom_type[geom],
            )
            if distance >= 0:
                distances.append(distance)
        # A near silhouette miss may seed a repair, but keep the original failure
        # and never count a neighbouring pixel as a measured intersection.
        if meshes and not distances:
            for radius in (1, 2, 3, 4):
                for angle in np.arange(8) * np.pi / 4:
                    pixel = uv + radius * np.array([np.cos(angle), np.sin(angle)])
                    if np.any(pixel < 0) or np.any(pixel >= image_size):
                        continue
                    direction = rotations[index].T @ np.linalg.solve(
                        intrinsics[index], np.r_[pixel, 1.0]
                    )
                    direction /= np.linalg.norm(direction)
                    hits = [mujoco.mj_rayMesh(model, data, g, eye, direction) for g in meshes]
                    depth = min((hit for hit in hits if hit >= 0), default=None)
                    if depth is not None:
                        event["proposed_point_local_m"] = event["point_local_m"]
                        event["point_local_m"] = (
                            data.xmat[part].reshape(3, 3).T
                            @ (eye + depth * direction - data.xpos[part])
                        ).tolist()
                        event["image_anchor_binding"] = "estimated_nearby_mesh_intersection"
                        event["image_anchor_offset_px"] = (pixel - uv).tolist()
                        failed.append(event["event_id"])
                        break
                else:
                    continue
                break
            if event["event_id"] in failed:
                continue
        if not distances:
            event["image_anchor_binding"] = "observed_ray_misses_target_part"
            failed.append(event["event_id"])
            continue
        point = eye + min(distances) * ray
        event["proposed_point_local_m"] = event["point_local_m"]
        event["point_local_m"] = (
            data.xmat[part].reshape(3, 3).T @ (point - data.xpos[part])
        ).tolist()
        event["image_anchor_binding"] = "measured_ray_intersection"
    return failed
