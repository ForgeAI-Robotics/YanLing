"""Saved full-mesh task checks with actionable residuals, explicitly not dynamics."""

import json
from pathlib import Path

import mujoco
import numpy as np

from .motion_constraints import arm_acceleration, arm_reach_metrics, body_jerk_rms, wrist_violations
from .planning import deposit_metrics, signals, write_json
from .scene import Scene


def box_distances(vertices, centers, rotations, half_sizes):
    local = np.einsum("vgc,gcd->vgd", vertices[:, None] - centers, rotations)
    residual = np.abs(local) - half_sizes
    distance = np.linalg.norm(np.maximum(residual, 0), axis=-1) + np.minimum(residual.max(-1), 0)
    return distance, local, residual


def escape_direction(local, residual, rotation):
    axis = int(np.argmax(residual))
    normal = np.zeros(3)
    normal[axis] = 1 if local[axis] >= 0 else -1
    return rotation @ normal


def front_wall_crossing(vertices, center, rotation, half_size):
    """Foot must remain on the pedal side, even after crossing a thin wall."""
    local = (vertices - center) @ rotation
    mask = np.abs(local[:, 2]) < half_size[2]
    return max(0.0, float((local[mask, 1] + half_size[1]).max())) if mask.any() else 0.0


def check(source, plan_path, tolerance=0.003, minimum_contact=0.95):
    from .assets import foot_marker_indices

    source, plan_path = Path(source).resolve(), Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    generation = json.loads((source / "generation.json").read_text())
    base = Path(generation["body_source"])
    scene = Scene(base / "scene.xml", plan["assets"]["geometry"])
    m, d = scene.model, scene.data
    with np.load(source / "motion.npz") as z:
        human, joints = z["human_vertices"], z["human_joints"]
        faces = z["human_faces"]
        paper = z["object_vertices"][:, -len(scene.paper_vertices) :]
        fps = float(z["fps"])
        wrist_targets = z.get("requested_right_wrist_world")
    obj = np.load(source / "object_states.npz")
    boxes = np.array([g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX])
    sole = foot_marker_indices(human[0], joints[0], 8, 11)
    support = foot_marker_indices(human[0], joints[0], 7, 10)
    right_region = (
        np.minimum(
            np.linalg.norm(human[0] - joints[0, 8], axis=-1),
            np.linalg.norm(human[0] - joints[0, 11], axis=-1),
        )
        < 0.21
    )
    front_id = m.geom("bin_front").id
    wall_crossing = {"depth_m": 0.0}
    gaps, normals, held_frames, pedal_penetrations = [], [], [], []
    worst_human, worst_paper = {"depth_m": 0.0}, {"depth_m": 0.0}
    release = int(obj["detachment_frame"] if "detachment_frame" in obj else obj["release_frame"])
    ranges_ok, coupling_error, lid_open_at_release = True, 0.0, False
    paper_inside_frame = None
    paper_center_error = np.zeros(3)
    for t in range(len(human)):
        p, lid = obj["native_pedal_lid_states"][t]
        scene.set_state(float(p), float(lid))
        # A wall SDF alone misses vertices that crossed all the way through into
        # the hollow container. The foot contact requires the outer half-space.
        front_rotation = d.geom_xmat[front_id].reshape(3, 3)
        crossing = front_wall_crossing(
            human[t, right_region],
            d.geom_xpos[front_id],
            front_rotation,
            m.geom_size[front_id],
        )
        if crossing > wall_crossing["depth_m"]:
            wall_crossing = {
                "depth_m": crossing,
                "frame": t,
                "escape_direction_world": (-front_rotation[:, 1]).tolist(),
                "foot_phase": float(signals(plan, t / fps)[1]),
            }
        ranges_ok &= bool(
            m.jnt_range[scene.pedal, 0] - 1e-6 <= p <= m.jnt_range[scene.pedal, 1] + 1e-6
            and m.jnt_range[scene.lid, 0] - 1e-6 <= lid <= m.jnt_range[scene.lid, 1] + 1e-6
        )
        coupling_error = max(
            coupling_error,
            abs(float(lid - np.polynomial.polynomial.polyval(p, scene.polynomial))),
        )
        if t == release:
            lid_open_at_release = bool(lid >= plan["mechanism"]["open_lid_rad"] - 1e-4)
            desired = d.xpos[m.body("bin").id] + d.xmat[m.body("bin").id].reshape(
                3, 3
            ) @ np.asarray(plan["targets"]["paper_release_local_m"])
            paper_center_error = obj["paper_position"][t] - desired
        if plan["windows"]["foot_hold"][0] <= t / fps <= plan["windows"]["foot_hold"][1]:
            pg = m.geom("pedal_geom").id
            rotation = d.geom_xmat[pg].reshape(3, 3)
            local = (human[t, sole] - d.geom_xpos[pg]) @ rotation
            mask = np.all(np.abs(local[:, :2]) <= m.geom_size[pg, :2] - 0.001, axis=1)
            signed = local[mask, 2] - m.geom_size[pg, 2]
            gaps.append(float(signed[np.argmin(np.abs(signed))]) if len(signed) else None)
            normals.append(rotation[:, 2].copy())
            held_frames.append(t)
            pedal_distance, _, _ = box_distances(
                human[t],
                d.geom_xpos[pg : pg + 1],
                rotation[None],
                m.geom_size[pg : pg + 1],
            )
            pedal_penetrations.append(max(0.0, -float(pedal_distance.min())))
        distances, local, residual = box_distances(
            human[t],
            d.geom_xpos[boxes],
            d.geom_xmat[boxes].reshape(-1, 3, 3),
            m.geom_size[boxes],
        )
        vi, gi = np.unravel_index(distances.argmin(), distances.shape)
        depth = max(0.0, -float(distances[vi, gi]))
        if depth > worst_human["depth_m"]:
            worst_human = {
                "depth_m": depth,
                "frame": t,
                "human_vertex": int(vi),
                "geom": m.geom(boxes[gi]).name,
                "body_part": "right_foot" if right_region[vi] else "other",
                "escape_direction_world": escape_direction(
                    local[vi, gi],
                    residual[vi, gi],
                    d.geom_xmat[boxes[gi]].reshape(3, 3),
                ).tolist(),
            }
        if t >= release:
            distances, _, _ = box_distances(
                paper[t],
                d.geom_xpos[boxes],
                d.geom_xmat[boxes].reshape(-1, 3, 3),
                m.geom_size[boxes],
            )
            vi, gi = np.unravel_index(distances.argmin(), distances.shape)
            depth = max(0.0, -float(distances[vi, gi]))
            if depth > worst_paper["depth_m"]:
                worst_paper = {
                    "depth_m": depth,
                    "frame": t,
                    "paper_vertex": int(vi),
                    "geom": m.geom(boxes[gi]).name,
                }
            b = m.body("bin").id
            pp = (paper[t] - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
            inside = bool(np.all(pp >= scene.lower - 0.0002) and np.all(pp <= scene.upper + 0.0002))
            if inside and paper_inside_frame is None:
                paper_inside_frame = t
    contact_fraction = sum(g is not None and abs(g) <= tolerance for g in gaps) / max(1, len(gaps))
    floor_penetration = max(0.0, -float(human[:, :, 2].min()))
    support_centers = human[:, support].mean(1)
    support_slip = float(
        np.linalg.norm(support_centers[:, :2] - support_centers[0, :2], axis=-1).max()
    )
    support_min = human[:, support, 2].min(1)
    support_contact = float(np.mean(np.abs(support_min) <= tolerance))
    failure_codes = []
    reach = {"status": "not_evaluated_missing_wrist_targets"}
    if wrist_targets is not None:
        first_reach = int(np.ceil(plan["windows"]["hand_in"][0] * fps))
        reach = arm_reach_metrics(joints, wrist_targets, np.arange(first_reach, release + 1))
        if reach["unreachable_frames"]:
            failure_codes.append("human_wrist_target_out_of_reach")
        if reach["missed_target_frames"]:
            failure_codes.append("human_wrist_target_missed")
    if worst_human["depth_m"] > tolerance:
        failure_codes.append("human_prop_penetration")
    if wall_crossing["depth_m"] > tolerance:
        failure_codes.append("foot_wall_crossing")
    if worst_paper["depth_m"] > tolerance:
        failure_codes.append("paper_prop_penetration")
    if floor_penetration > tolerance:
        failure_codes.append("ground_penetration")
    if not inside:
        failure_codes.append("paper_outside")
    if contact_fraction < minimum_contact:
        failure_codes.append("pedal_contact_gap")
    if not ranges_ok or coupling_error > 1e-5:
        failure_codes.append("mechanism_violation")
    if (
        not lid_open_at_release
        or paper_inside_frame is None
        or paper_inside_frame / fps >= plan["windows"]["unpress"][0]
    ):
        failure_codes.append("task_event_order")
    if abs(float(obj["native_pedal_lid_states"][-1, 1])) > 0.01:
        failure_codes.append("lid_not_closed")
    if support_slip > 0.02 or support_contact < minimum_contact:
        failure_codes.append("support_foot_motion")
    if not generation.get("animated_grasp_enclosure", {}).get("accepted", False):
        failure_codes.append("grasp_not_enclosed")
    grasp_load = generation.get("grasp_load")
    if grasp_load and not grasp_load["feasible"]:
        failure_codes.append("grasp_load_infeasible")
    opening_start = generation.get("finger_release_start_seconds", -1)
    if opening_start < plan["windows"]["finger_release"][0] - 1e-6 or not (
        0 <= release / fps - opening_start <= 0.3
    ):
        failure_codes.append("grasp_release_timing")
    deposit = None
    if limits := plan.get("deposit_motion"):
        deposit = deposit_metrics(
            obj["paper_position"], obj["paper_rotation"], np.arange(len(human)) / fps,
            int(obj["release_frame"]), release,
            allow_level_yaw="max_held_yaw_change_deg" in limits,
        )
        if any(value > limits[key] for key, value in deposit.items()):
            failure_codes.append("deposit_motion_not_steady")
    if generation["max_hand_paper_proxy_penetration_m"] > tolerance:
        failure_codes.append("grasp_penetration")
    if generation["hand_surface_within_2mm_fraction"] < 0.005:
        failure_codes.append("grasp_contact_missing")
    wrist_metrics = generation.get("wrist_ergonomics")
    if wrist_metrics:
        failure_codes.extend(wrist_violations(wrist_metrics))
    anatomy = generation.get("anatomical_wrist")
    if anatomy and anatomy["violation_frames"]:
        failure_codes.append("human_anatomical_wrist_limit")
    release_clearance = generation.get("release_clearance")
    if release_clearance and release_clearance["peak_hand_bottle_penetration_m"] > tolerance:
        failure_codes.append("hand_bottle_collision_during_release")
    with np.load(source / "smplx_motion.npz") as motion:
        gender = str(motion["gender"]).upper()
        arm_motion = arm_acceleration(motion["local_axis_angle"], fps)
    arm_limit = 35.0 * max(1., (8. / plan["duration_seconds"])**2)
    if any(joint["peak_rad_s2"] > arm_limit for joint in arm_motion.values()):
        failure_codes.append("right_arm_acceleration")
    body_collisions = None
    if generation.get("grasp_enclosure", {}).get("fixed_finger_articulation"):
        import pickle

        from .collision_audit import audit_body_collisions
        from .runtime import model_path

        with np.load(model_path("smplx") / f"SMPLX_{gender}.npz") as subject:
            labels = subject["weights"].argmax(axis=1)
        with (model_path("author") / "data/smpl_all_models/MANO_SMPLX_vertex_ids.pkl").open("rb") as stream:
            hand = pickle.load(stream)["right_hand"]
        with np.load(Path(generation["grasp_source"]) / "collision_proxy.npz") as proxy:
            body_collisions = audit_body_collisions(
                human, joints, faces, labels, hand, proxy["vertices"], obj["paper_position"],
                obj["paper_rotation"], int(obj["release_frame"]),
            )
        if body_collisions["bottle_body_collision_frames"]:
            failure_codes.append("bottle_body_collision")
        if body_collisions["right_forearm_or_hand_self_collision_frames"]:
            failure_codes.append("right_arm_body_self_collision")
    result = {
        "mode": "full saved human/prop meshes against native box geometry; kinematic checks",
        "frames": len(human),
        "tolerance_m": tolerance,
        "max_human_ground_penetration_m": floor_penetration,
        "max_human_prop_vertex_penetration": worst_human,
        "right_foot_front_wall_crossing": wall_crossing,
        "max_paper_prop_vertex_penetration_after_release": worst_paper,
        "paper_entire_final_mesh_inside_bin": inside,
        "paper_first_entirely_inside_seconds": paper_inside_frame / fps
        if paper_inside_frame is not None
        else None,
        "paper_release_center_error_world_m": paper_center_error.tolist(),
        "mechanism_ranges_ok": ranges_ok,
        "mechanism_max_equality_error_rad": coupling_error,
        "lid_open_at_release": lid_open_at_release,
        "deposit_motion": deposit,
        "wrist_ergonomics": wrist_metrics,
        "anatomical_wrist": anatomy,
        "arm_reach": reach,
        "release_clearance": release_clearance,
        "body_collisions": body_collisions,
        "right_arm_motion": arm_motion,
        "body_joint_jerk_rms_m_s3": body_jerk_rms(joints, fps),
        "right_arm_acceleration_limit_rad_s2": arm_limit,
        "lid_final_rad": float(obj["native_pedal_lid_states"][-1, 1]),
        "held_foot_surface_contact_within_3mm_fraction": contact_fraction,
        "held_foot_signed_gap_median_m": float(np.median([g for g in gaps if g is not None]))
        if any(g is not None for g in gaps)
        else None,
        "held_foot_surface_max_nearest_gap_m": max(
            (abs(g) for g in gaps if g is not None), default=None
        ),
        "held_pedal_normal_world": np.mean(normals, axis=0).tolist() if normals else None,
        "held_contact_frames": held_frames,
        "held_foot_signed_gaps_m": gaps,
        "held_pedal_normals_world": np.asarray(normals).tolist(),
        "held_pedal_penetrations_m": pedal_penetrations,
        "left_support_max_slip_m": support_slip,
        "left_support_contact_fraction": support_contact,
        "left_support_signed_gap_per_frame_m": support_min.tolist(),
        "max_hand_paper_proxy_penetration_m": generation["max_hand_paper_proxy_penetration_m"],
        "grasp_enclosure": generation.get("animated_grasp_enclosure", {}),
        "grasp_load": grasp_load,
        "failures": [{"code": code} for code in failure_codes],
        "reference_geometry_within_3mm": not failure_codes,
        "accepted": not failure_codes,
        "full_body_dynamic_execution_verified": False,
    }
    write_json(source / "geometry_assessment.json", result)
    write_json(
        source / "foot_contact_residuals.json",
        {"frames": held_frames, "signed_gap_m": gaps},
    )
    return result
