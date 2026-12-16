"""Generate a native SMPL-X reference for a bounded palm push."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import trimesh
from human_body_prior.body_model.body_model import BodyModel
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .assets import geometry_mesh
from .biomechanics import (
    PUSH_WRIST_LIMIT_DEG,
    anatomical_elbow_report,
    anatomical_wrist_report,
    refine_reach,
    wrist_basis,
    wrist_components,
)
from .checking import box_distances
from .grasp import global_rotations
from .hands import align_limb
from .motion_constraints import arm_frames, arm_reach_metrics, minimum_jerk_phase
from .runtime import model_path


def animate(source, output, task_plan):
    output = Path(output)
    plan = json.loads(Path(task_plan).read_text())
    model = mujoco.MjModel.from_xml_path(plan["scene"])
    sim = mujoco.MjData(model)
    contact = model.geom(plan["contact_geom"]).id
    link = model.body(plan["body"]).id
    address = model.joint(plan["joint"]).qposadr[0]
    fps = 30
    times = np.arange(round(plan["duration_s"] * fps) + 1) / fps
    pushed = minimum_jerk_phase(times, *plan["push_s"])
    qpos = np.broadcast_to(model.qpos0, (len(times), model.nq)).copy()
    qpos[:, address] = plan["joint_start"] + (plan["joint_end"] - plan["joint_start"]) * pushed
    colors = []
    object_meshes, anchors, normals, centers, rotations = [], [], [], [], []
    visible_geoms = [g for g in range(model.ngeom)
                     if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    boxes = [g for g in visible_geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    unsupported_collision = [g for g in visible_geoms if model.geom_contype[g] and g not in boxes]
    if unsupported_collision:
        raise ValueError("Palm push validation requires box collision proxies for all asset links")
    for frame, state in enumerate(qpos):
        sim.qpos[:] = state
        mujoco.mj_forward(model, sim)
        rotation = sim.xmat[link].reshape(3, 3)
        anchors.append(sim.xpos[link] + rotation @ plan["anchor_body_m"])
        normals.append(rotation @ plan["normal_body"])
        centers.append(sim.geom_xpos[boxes].copy())
        rotations.append(sim.geom_xmat[boxes].reshape(-1, 3, 3).copy())
        pieces = [geometry_mesh(model, sim, g) for g in visible_geoms]
        if not frame:
            colors = np.concatenate([np.tile(model.geom_rgba[g] * 255, (len(m.faces), 1))
                                     for g, m in zip(visible_geoms, pieces, strict=True)])
        object_meshes.append(trimesh.util.concatenate(pieces))
    anchors, normals = np.asarray(anchors), np.asarray(normals)
    if (np.diff(anchors, axis=0) * normals[:-1]).sum() >= -1e-4:
        raise ValueError("The contact surface cannot drive the specified joint in compression")

    params = dict(np.load(source))
    shape = torch.as_tensor(params["betas"].reshape(1, -1), device="cuda")
    body = BodyModel(str(model_path("smplx") / f"SMPLX_{str(params['gender']).upper()}.npz"),
                     num_betas=16).cuda()

    def mesh(angles, translation):
        aa = torch.as_tensor(angles, device="cuda")
        tr = torch.as_tensor(translation, device="cuda")
        with torch.no_grad():
            return body(root_orient=aa[:, 0], pose_body=aa[:, 1:].reshape(-1, 63),
                        pose_hand=torch.zeros((len(aa), 90), device="cuda"),
                        trans=tr, betas=shape.expand(len(aa), -1))

    initial = params["local_axis_angle"]
    translation = params["transl"].copy()
    translation[0, 2] -= float(mesh(initial, translation).v[0, :, 2].min())
    start = mesh(initial, translation)
    start_joints = start.Jtr[0].cpu().numpy()
    with torch.no_grad():
        neutral = body(betas=shape)
    rest = neutral.Jtr[0]
    parents = body.kintree_table[0, :22].cpu().numpy()
    wrist_axes = wrist_basis(rest.cpu().numpy())
    # The right thumb lies on the palmar side of the neutral joint plane.
    direction = wrist_axes[:, 1]
    if np.dot(direction, (rest[52] - rest[21]).cpu()) < 0:
        direction = -direction
    skin = neutral.v[0].cpu().numpy() - rest[21].cpu().numpy()
    weights = np.load(model_path("smplx") / f"SMPLX_{str(params['gender']).upper()}.npz")["weights"]
    longitudinal = skin @ wrist_axes[:, 2]
    palm_mask = (weights[:, 21] > .35) & (longitudinal > .025) & (longitudinal < .095)
    palm = np.flatnonzero(palm_mask)
    palm = palm[np.argsort(skin[palm] @ direction)[-12:]]
    if len(palm) < 3:
        raise ValueError("Palm contact patch missing on this body shape")
    initial_r = global_rotations(initial, parents)[0]
    active = minimum_jerk_phase(times, *plan["reach_s"]) * (1 - minimum_jerk_phase(times, *plan["withdraw_s"]))
    torso = np.tile(initial, (len(times), 1, 1))
    roots = np.repeat(start_joints[None, 0], len(times), axis=0)
    span = (times >= plan["reach_s"][1]) & (times <= plan["withdraw_s"][0])
    choices = []
    for roll in np.deg2rad([0, 32, -32, 65, -65, 90, -90]):
        palm_frames = []
        for normal in normals:
            fingers = Rotation.from_rotvec(roll * normal).apply([0., 0., 1.])
            rotation, _ = Rotation.align_vectors([-normal, fingers], [direction, wrist_axes[:, 2]])
            palm_frames.append(rotation.as_matrix())
        palm_frames = np.asarray(palm_frames)
        offsets = skin[palm].mean(0)
        target = anchors - palm_frames @ offsets + .001 * normals
        upper = (rest[19] - rest[17]).cpu().numpy()
        lower = (rest[21] - rest[19]).cpu().numpy()
        _, fore, actual = arm_frames(start_joints[17][None], target, palm_frames,
                                     start_joints[19][None], initial_r[17][None], upper, lower)
        local = Rotation.from_matrix(fore.transpose(0, 2, 1) @ palm_frames).as_rotvec()
        utilization = (
            np.abs(wrist_components(local[span], wrist_axes)) / np.deg2rad(PUSH_WRIST_LIMIT_DEG)
        ).max()
        score = (float(max(0., np.linalg.norm(actual - target, axis=1).max() - .002)),
                 float(utilization + .05 * abs(roll)))
        choices.append((score, target, palm_frames))
    _, target, palm_frames = min(choices, key=lambda row: row[0])
    reach_start, reach_end = plan["reach_s"]
    leave_start, leave_end = plan["withdraw_s"]
    position_phase = minimum_jerk_phase(times, reach_start + .25, reach_end) * (
        1 - minimum_jerk_phase(times, leave_start, leave_end - .25)
    )
    orientation_phase = minimum_jerk_phase(times, reach_start, reach_end - .35) * (
        1 - minimum_jerk_phase(times, leave_start + .35, leave_end)
    )
    wrist_goals = start_joints[21] + position_phase[:, None] * (target - start_joints[21])
    video_targets = None
    if "video_condition" in plan:
        from .video_condition import JOINTS, registered_targets

        video_targets = registered_targets(plan["video_condition"], plan["video_registration_joints"], times)
        points, weights = video_targets
        wrist = JOINTS.index(21)
        carry_weight = (1 - position_phase) * weights[:, wrist]
        wrist_goals += carry_weight[:, None] * (points[:, wrist] - wrist_goals)
    relative = Rotation.from_matrix(palm_frames @ initial_r[21].T).as_rotvec()
    wrist_rotations = Rotation.from_rotvec(orientation_phase[:, None] * relative).as_matrix() @ initial_r[21]
    seeded, _, _, _, desired = align_limb(
        body, params["betas"].reshape(1, -1), torso, roots, wrist_rotations, parents,
        wrist_goals - start_joints[21], fps, phase=np.ones(len(times)), exact_orientation=True,
    )
    solved, shifts, _, _ = refine_reach(
        rest, parents, seeded, roots, desired, wrist_rotations, active, iterations=300, hinge_elbow=True, video_targets=video_targets,
    )
    translations = translation + shifts
    repairs = []
    contact_box = boxes.index(contact)
    box_sizes = model.geom_size[boxes]
    for attempt in range(4):
        meshes = [mesh(solved[a:a + 32], translations[a:a + 32]) for a in range(0, len(times), 32)]
        vertices = np.concatenate([part.v.cpu().numpy() for part in meshes])
        joints = np.concatenate([part.Jtr.cpu().numpy() for part in meshes])
        distances = [box_distances(v, p, r, box_sizes)[0]
                     for v, p, r in zip(vertices, centers, rotations, strict=True)]
        depth = np.maximum(0., -np.asarray([d[:, contact_box].min() for d in distances]))
        palm_distances = np.asarray([d[palm, contact_box] for d in distances])
        coverage = float(np.mean(np.min(np.abs(palm_distances[span]), axis=1) <= .010))
        if (depth.max() <= .003 and coverage >= .90) or attempt == 3:
            break
        # Correct excessive intrusion and restore lost contact using the posed
        # mesh. Limit inward correction by the closest point on the whole mesh.
        nearest = np.asarray([d[:, contact_box].min() for d in distances])
        pull = np.minimum((palm_distances.min(axis=1) - .006).clip(min=0.),
                          (nearest + .001).clip(min=0.))
        pull *= span
        offset = np.clip(gaussian_filter1d(1.18 * (depth - .001).clip(min=0.) - pull, 1.5),
                         -.012, .025)
        desired += offset[:, None] * normals
        repairs.append({"iteration": attempt, "peak_contact_geom_overlap_m": float(depth.max()),
                        "palm_contact_fraction": coverage,
                        "peak_normal_offset_m": float(np.abs(offset).max())})
        solved, shift, _, _ = refine_reach(
            rest, parents, solved, joints[:, 0], desired, wrist_rotations, active,
            iterations=160, hinge_elbow=True, video_targets=video_targets,
        )
        translations += shift
    frame_ids = np.arange(len(times))
    reach = arm_reach_metrics(joints, desired, frame_ids)
    wrist = anatomical_wrist_report(solved[:, 21], wrist_axes, frame_ids, limits=PUSH_WRIST_LIMIT_DEG)
    elbow = anatomical_elbow_report(solved[:, 19], wrist_axes)
    foot_shifts = np.linalg.norm(joints[:, [7, 8, 10, 11]] - start_joints[[7, 8, 10, 11]], axis=-1)
    metrics = {
        "contact_fraction": coverage,
        "peak_body_asset_penetration_m": max(0., -float(min(d.min() for d in distances))),
        "peak_foot_anchor_error_m": float(foot_shifts.max()),
        "ground_penetration_m": max(0., -float(vertices[:, :, 2].min())),
        "arm_reach": reach, "anatomical_wrist": wrist, "anatomical_elbow": elbow,
        "repairs": repairs,
    }
    failures = []
    if metrics["contact_fraction"] < .90:
        failures.append("palm_contact_loss")
    if metrics["peak_body_asset_penetration_m"] > .003:
        failures.append("human_prop_penetration")
    if metrics["peak_foot_anchor_error_m"] > .018 or metrics["ground_penetration_m"] > .008:
        failures.append("support_pose_changed")
    if reach["max_torso_inclination_deg"] > 30.:
        failures.append("excessive_torso_inclination")
    if reach["missed_target_frames"] or reach["unreachable_frames"] or wrist["violation_frames"]:
        failures.append("human_reach_or_wrist")
    if elbow["violation_frames"]:
        failures.append("human_elbow_hinge")
    metrics.update(accepted=not failures, failures=[{"code": f} for f in failures])
    for name, data in (("geometry_assessment.json", metrics),
                       ("generation.json", {"operator": "palm_push", "physics_simulation": False})):
        (output / name).write_text(json.dumps(data, indent=2) + "\n")
    np.savez_compressed(output / "smplx_motion.npz", local_axis_angle=solved, transl=translations,
                        hand_axis_angle=np.zeros((len(times), 30, 3), dtype=np.float32),
                        betas=params["betas"], gender=params["gender"], fps=fps)
    np.savez_compressed(output / "object_states.npz", qpos=qpos, fps=fps)
    motion = {
        "human_vertices": vertices, "human_joints": joints, "human_faces": body.f.cpu().numpy(),
        "object_vertices": np.stack([m.vertices for m in object_meshes]),
        "object_faces": object_meshes[0].faces, "object_face_colors": colors.astype(np.uint8),
        "fps": fps, "floor_height": 0., "mode_label": "Native SMPL-X palm-push reference",
    }
    np.savez_compressed(output / "motion.npz", **motion)
    motion.update(camera_targets=joints[:, 21], camera_span=.34)
    np.savez_compressed(output / "hand_detail.npz", **motion)
