"""Shared stance-foot slip measurement for simulated and imagined states."""

import torch
from supermimic.kinematics.rotations import quat_apply

from .ego_visibility import read_body_poses

FOOT_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


class SupportSlip:
    def __init__(self, motion):
        self.motion = motion
        self.indices = tuple(motion.cfg.body_names.index(name) for name in FOOT_NAMES)
        model = motion._env.sim.mj_model
        offsets, radii = [], []
        for side in ("left", "right"):
            geoms = [model.geom(f"robot/{side}_foot{i}_collision") for i in range(1, 8)]
            positions = motion.paper.new_tensor([g.pos.tolist() for g in geoms])
            rotations = motion.paper.new_tensor([g.quat.tolist() for g in geoms])
            sizes = motion.paper.new_tensor([g.size.tolist() for g in geoms])
            axes = quat_apply(rotations, positions.new_tensor((0.0, 0.0, 1.0)).expand_as(positions))
            ends = axes * sizes[:, 1:2]
            offsets.append(torch.cat((positions - ends, positions + ends), dim=0))
            radii.append(sizes[:, 0].repeat(2))
        self.offsets = torch.stack(offsets)
        self.radii = torch.stack(radii)
        frames = torch.arange(motion.library.num_frames, device=motion.paper.device)
        ref = motion.library.bodies(frames)
        heights, speeds = self.foot_state(
            ref.pos_w[:, self.indices],
            ref.quat_w[:, self.indices],
            ref.lin_vel_w[:, self.indices],
            ref.ang_vel_w[:, self.indices],
        )
        self.planned_support = (heights < 0.015) & (speeds < 0.12)
        self.planned_support[:, 1] &= ~motion.press

    def foot_state(self, position, rotation, linear, angular):
        offsets = self.offsets.expand(*rotation.shape[:-1], -1, -1)
        world = quat_apply(rotation.unsqueeze(-2).expand(*offsets.shape[:-1], 4), offsets)
        z = position[..., None, 2] + world[..., 2] - self.radii
        lowest, index = z.min(dim=-1)
        point = world.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
        velocity = linear + torch.linalg.cross(angular, point, dim=-1)
        return lowest, velocity[..., :2].norm(dim=-1)

    def simulation_features(self, origins):
        motion = self.motion
        linear = motion.robot_body_lin_vel_w[:, self.indices]
        angular = motion.robot_body_ang_vel_w[:, self.indices]
        return read_body_poses(motion, self.indices, origins), torch.cat(
            (linear, angular), dim=-1
        ).flatten(1)

    def measure(self, frame, poses, velocity):
        poses = poses.unflatten(-1, (2, 7))
        velocity = velocity.unflatten(-1, (2, 6))
        height, speed = self.foot_state(
            poses[..., :3], poses[..., 3:], velocity[..., :3], velocity[..., 3:]
        )
        support = self.planned_support[self.motion.next_frame[frame]]
        near_ground = ((0.025 - height) / 0.020).clamp(0.0, 1.0)
        return speed, support * near_ground

    def penalty(self, frame, poses, velocity):
        speed, support = self.measure(frame, poses, velocity)
        scaled = ((speed - 0.03).relu() / 0.15).square()
        return (support * scaled / (1.0 + scaled)).sum(-1) / support.sum(-1).clamp_min(1.0)
