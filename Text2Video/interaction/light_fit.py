"""Fit a single SMPL-H subject to LIGHT joints, preserving object-relative motion."""

import json

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, rotation_6d_to_matrix
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from smplx import SMPLH
from smplx.lbs import batch_rigid_transform

from ..artifacts import write_json
from .video_condition import JOINTS, audit_prefix, registered_targets

FPS = 30
# LIGHT stores Y-up positions and the first two rows of the object rotation.
UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)


def fit(body, targets, flexion, prefix):
    n = len(targets)
    rest = body.J_regressor @ body.v_template
    joints = rest.expand(n, -1, -1)
    translation = targets[:, 0] - rest[0]
    lateral = targets[:, 1] - targets[:, 2]
    spine = targets[:, 12] - targets[:, 0]
    root = rotation_6d_to_matrix(torch.cat([lateral, spine], -1)).transpose(1, 2)
    # Start with the arms beside the torso. A T-pose can fit the fingers by
    # twisting the spine and bending the neck away from the predicted head.
    angles = torch.zeros(n, 51, 3, device="cuda")
    angles[:, 15, 2] = -1.2
    angles[:, 16, 2] = 1.2
    angles.requires_grad_()
    pelvis = torch.zeros(n, 3, device="cuda", requires_grad=True)
    solver = torch.optim.Adam([angles, pelvis], lr=0.07)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(solver, 220)
    if prefix:
        positions, confidence = registered_targets(
            prefix, targets[0].cpu().numpy(), np.arange(n) / FPS
        )
        observed = torch.from_numpy(positions).cuda()
        weights = torch.from_numpy(confidence).cuda()
    for _ in range(220):
        rotations = torch.cat(
            [(root @ axis_angle_to_matrix(pelvis))[:, None], axis_angle_to_matrix(angles)], dim=1
        )
        xyz, _ = batch_rigid_transform(rotations, joints, body.parents)
        xyz = xyz + translation[:, None]
        delta = xyz - targets
        loss = delta[:, :22].square().mean() + delta[:, 22:].square().mean()
        loss += 0.35 * delta[:, 16:22].square().mean()
        loss += 0.0008 * angles[:, [2, 5, 8, 11, 14]].square().mean()
        loss += 0.0001 * (angles[:, 21:].norm(dim=-1) - flexion).square().mean()
        loss += 0.00005 * angles.square().mean() + 0.002 * angles.diff(dim=0).square().mean()
        if prefix:
            error = (xyz[:, JOINTS] - observed).norm(dim=-1)
            loss += 0.01 * (weights * error).mean()
        solver.zero_grad()
        loss.backward()
        solver.step()
        schedule.step()
    with torch.no_grad():
        pose = angles.detach().flatten(1)
        from pytorch3d.transforms import matrix_to_axis_angle

        orient = matrix_to_axis_angle(root @ axis_angle_to_matrix(pelvis))
        output = body(
            global_orient=orient,
            body_pose=pose[:, :63],
            left_hand_pose=pose[:, 63:108],
            right_hand_pose=pose[:, 108:],
            transl=translation,
            betas=body.betas.expand(n, -1),
        )
    return (
        output.vertices.cpu().numpy(),
        output.joints[:, :52].cpu().numpy(),
        torch.cat([orient, pose], 1).cpu().numpy(),
        translation.cpu().numpy(),
    )


def reconstruct(work, folder, mesh, motion):
    spec = json.loads((folder / "task_plan.json").read_text())
    prefix = spec.get("video_condition")
    body = (
        SMPLH(str(work / "models/smplh/SMPLH_NEUTRAL.pkl"), use_pca=False, flat_hand_mean=True)
        .cuda()
        .requires_grad_(False)
    )
    motion = gaussian_filter1d(motion, 1.2, axis=0)
    target = motion[:, :156].reshape(-1, 52, 3) @ UP.T
    vertices, joints, pose, translation = fit(
        body, torch.from_numpy(target).cuda(), torch.from_numpy(motion[:, 156:186]).cuda(), prefix
    )
    rotation = UP @ rotation_6d_to_matrix(torch.from_numpy(motion[:, 186:192])).numpy()
    center = motion[:, 192:] @ UP.T
    if len(mesh.faces) > 6000:
        mesh = mesh.simplify_quadric_decimation(face_count=6000)
    points = np.asarray(mesh.vertices, dtype="f")
    objects = points @ rotation.transpose(0, 2, 1) + center[:, None]
    if not all(np.isfinite(a).all() for a in (objects, vertices, joints, pose)):
        raise ValueError("Non-finite mesh fit")
    error = np.linalg.norm(joints - target, axis=2)
    if error.mean() > 0.08 or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4):
        raise ValueError("Unusable joint fit or degenerate object rotation")
    local = (joints[:, 22:] - center[:, None]) @ rotation
    gap = cKDTree(points).query(local)[0].reshape(len(joints), 2, 15).min(axis=2)
    metrics = {
        "mean_joint_error_m": float(error.mean()),
        "p95_joint_error_m": float(np.percentile(error, 95)),
        "nearest_finger_vertex_m": gap.tolist(),
        "object_travel_m": np.ptp(center, axis=0).tolist(),
    }
    write_json(folder / "fit.json", metrics)
    lo = np.minimum(vertices.min((0, 1)), objects.min((0, 1)))
    hi = np.maximum(vertices.max((0, 1)), objects.max((0, 1)))
    np.savez(
        folder / "motion.npz",
        human_vertices=vertices,
        human_faces=body.faces,
        human_joints=joints,
        poses=pose,
        transl=translation,
        object_vertices=objects,
        object_faces=mesh.faces,
        object_rotation=rotation,
        object_translation=center,
        fps=FPS,
        camera_direction=np.array([0.55, -1.27, 0.32]),
        camera_target=(lo + hi) / 2,
        camera_span=max(np.ptp(np.vstack((lo, hi)), axis=0).max(), 1.4),
        floor_height=lo[2],
    )
    if prefix:
        write_json(
            folder / "video_fit.json", audit_prefix(prefix, folder / "motion.npz", target[0])
        )
