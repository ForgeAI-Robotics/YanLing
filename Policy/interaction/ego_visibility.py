"""Batched head-camera bin visibility for the simulator and imagined trajectories."""

import json
from pathlib import Path

import numpy as np
import torch
from supermimic.kinematics.rotations import matrix_from_quat, quat_apply

BODY_NAMES = (
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


class EgoBinVisibility:
    """Project several bin surface points and estimate arm occlusion with body proxies."""

    def __init__(self, profile, model, reference):
        calibration = json.loads(Path(profile).read_text())
        camera = calibration["intrinsics"]
        transform = np.asarray(calibration["torso_T_optical"], dtype=float)
        resolution = np.asarray([camera["width"], camera["height"]], dtype=float)
        intrinsics = np.asarray([camera[key] for key in ("fx", "fy", "cx", "cy")], dtype=float)
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1.0)
            or not np.isfinite(intrinsics).all()
            or min(intrinsics[:2]) <= 0
            or min(resolution) <= 0
        ):
            raise ValueError("Invalid head RGB calibration")
        if not np.allclose(camera.get("distortion_coefficients", 0), 0):
            raise ValueError("Use rectified head RGB intrinsics for visibility")
        self.resolution = reference.new_tensor(resolution)
        self.focal = reference.new_tensor(intrinsics[:2])
        self.principal = reference.new_tensor(intrinsics[2:])
        self.torso_to_optical = reference.new_tensor(transform)
        # Samples on the four vertical walls and along the top; far-side
        # samples alone cannot pass the visibility test.
        front = model.geom("bin/bin_front")
        left = model.geom("bin/bin_left")
        height = float(front.pos[2] + front.size[2])
        width = abs(float(left.pos[0])) + float(left.size[0])
        depth = abs(float(front.pos[1])) + float(front.size[1])
        self.wall_centers = reference.new_tensor(
            [[0, -depth, 0], [0, depth, 0], [-width, 0, 0], [width, 0, 0]]
        )
        self.wall_normals = reference.new_tensor([[0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]])
        self.height_offsets = reference.new_tensor(
            [[0, 0, height * fraction] for fraction in (0.26, 0.58, 0.89)]
        )
        self.arm_radii = reference.new_tensor([0.07, 0.064, 0.055, 0.05]).repeat(2)

    def measure(self, state, poses):
        poses = poses.reshape(*state.shape[:-1], len(BODY_NAMES), 7)
        torso = poses[..., 0, :]
        torso_rotation = matrix_from_quat(torso[..., 3:7])
        origin = torso[..., :3] + torso_rotation @ self.torso_to_optical[:3, 3]
        camera_to_world = torso_rotation @ self.torso_to_optical[:3, :3]

        bin_center, bin_rotation = state[..., 71:74], state[..., 74:78]
        toward_camera = (origin - bin_center).unsqueeze(-2).expand(*state.shape[:-1], 4, 3)
        normals = quat_apply(
            bin_rotation.unsqueeze(-2).expand(*state.shape[:-1], 4, 4),
            self.wall_normals.expand_as(toward_camera),
        )
        facing = (normals * toward_camera).sum(-1) > 0
        local = (self.wall_centers[:, None, :] + self.height_offsets[None, :, :]).reshape(12, 3)
        world = quat_apply(
            bin_rotation.unsqueeze(-2).expand(*state.shape[:-1], 12, 4),
            local.expand(*state.shape[:-1], 12, 3),
        ) + bin_center.unsqueeze(-2)
        ray = world - origin.unsqueeze(-2)
        optical = ray @ camera_to_world
        z = optical[..., 2]
        pixels = self.focal * optical[..., :2] / z.clamp_min(0.03).unsqueeze(-1) + self.principal
        border = torch.minimum(pixels, self.resolution - 1 - pixels).amin(-1)

        arms = poses[..., 1:, :3].reshape(*state.shape[:-1], 2, 3, 3)
        shoulder, elbow, wrist = arms.unbind(-2)
        blockers = torch.stack(
            (
                0.5 * (shoulder + elbow),
                elbow,
                0.45 * elbow + 0.55 * wrist,
                wrist + 0.2 * (wrist - elbow),
            ),
            -2,
        ).reshape(*state.shape[:-1], 8, 3) - origin.unsqueeze(-2)
        along = (ray.unsqueeze(-2) * blockers.unsqueeze(-3)).sum(-1)
        along = along / ray.square().sum(-1).clamp_min(1e-5).unsqueeze(-1)
        distance = (blockers.unsqueeze(-3) - along.unsqueeze(-1) * ray.unsqueeze(-2)).norm(dim=-1)
        clearance = distance - self.arm_radii
        occluding = (along > 0.035) & (along < 0.99)
        clearance = torch.where(occluding, clearance, 0.10).amin(-1)
        eligible = (
            facing.unsqueeze(-1).expand(*state.shape[:-1], 4, 3).reshape(*state.shape[:-1], 12)
        )

        valid = eligible & (z > 0.08) & (border >= 0.0) & (clearance > 0.0)
        # A thin edge is insufficient. Two samples must be clear. Soft margins
        # provide gradients before the bin crosses the edge of the view.
        quality = (
            torch.sigmoid(border / 22.0)
            * torch.sigmoid((z - 0.08) / 0.025)
            * torch.sigmoid(clearance / 0.015)
            * eligible
        )
        score = torch.topk(quality, k=2, dim=-1).values.amin(-1)
        visible = valid.sum(-1) >= 2
        return score, visible


def read_body_poses(motion, indices, origins):
    return torch.cat(
        tuple(
            torch.cat((motion.robot_body_pos_w[:, i] - origins, motion.robot_body_quat_w[:, i]), -1)
            for i in indices
        ),
        -1,
    )
