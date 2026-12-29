"""Shared differentiable reward for measured and imagined 50 Hz transitions."""

import torch
import torch.nn.functional as F
from supermimic.kinematics.rotations import quat_apply_inverse

from .ego_visibility import read_body_poses
from .environment import CORE, HAND_END
from .finger_geometry import FingerGeometry, in_object
from .paper_dynamics import InteractionObjective

TERMS = ("object", "contact", "interaction", "outcome", "stability")
BASE_WEIGHTS = (0.8, 1.0, 1.5, 2.0, 0.6)


def proximity(delta, scale):
    # A rational kernel keeps a gradient for reachable targets beyond one bandwidth.
    return (1 + (delta / scale).square().sum(-1)).reciprocal()


def grip_quality(points, reference, centre):
    """Distal links must approach their own object-relative contact sites."""
    quality = proximity(points - reference, 0.03)
    direction = F.normalize(points - centre, dim=-1, eps=0.005)
    opposition = (-(direction[:, :1] * direction[:, 1:]).sum(-1)).clamp(0, 1)
    pair = (quality[:, :1] * quality[:, 1:] * opposition).amax(-1)
    return 0.55 * quality.mean(-1) + 0.45 * pair


def stability(state):
    upright = (1 - 2 * state[:, 4:6].square().sum(-1)).clamp(0, 1)
    speed = state[:, 36:39].square().sum(-1) / 0.25**2 + state[:, 39:42].square().sum(-1) / 0.55**2
    return upright * (state[:, 2] / 0.65).clamp(0, 1) * torch.exp(-speed)


class InteractionReward:
    ego = None
    feedback_actor = None

    def __init__(self, task, cmd):
        self.task = task
        self.cmd = cmd
        self.weights = cmd.hand.new_ones(4)
        self.base = cmd.hand.new_tensor(BASE_WEIGHTS)
        frames = torch.arange(len(cmd.hand), device=cmd.device)
        ids = cmd.library.frame_clip
        self.end = cmd.library.last_frame_of(frames)
        self.terminal = (self.end - frames < 15).float()
        sides = ("right", "left") if task == "jug" else ("right",)
        self.nhands = len(sides)
        self.pose_indices = tuple(cmd.cfg.body_names.index(s + "_wrist_yaw_link") for s in sides)
        self.velocity_indices = () if task == "panel" else self.pose_indices
        self.fk = FingerGeometry(cmd._env.sim.mj_model, cmd.cfg.hand_names, sides, cmd.hand)
        bodies = cmd.library.bodies(frames)
        self.ref_wrists = torch.cat(
            (bodies.pos_w[:, self.pose_indices], bodies.quat_w[:, self.pose_indices]), -1
        )
        if task == "pedal":
            self.bin = InteractionObjective(
                cmd, grasp_safe=True, pedal_alignment=True, staged_reward=True
            )
            self.pose_indices = self.bin.pose_indices
            obj = cmd.paper
            pose = cmd.poses[ids]
            self.local_ref = quat_apply_inverse(pose[:, 3:7], obj[:, :3] - pose[:, :3])
            self.rest = (
                ~cmd.grasp
                & (self.local_ref > self.bin.lower).all(-1)
                & (self.local_ref < self.bin.upper).all(-1)
                & (obj[:, 7:10].square().sum(-1) < 0.25)
            ).float()
        else:
            obj = cmd.origins[ids] if task == "panel" else cmd.traj
            self.start = cmd.library.clip_start[ids]
            self.active = cmd.contact.float()
            self.approach = cmd.approach.float()
            if task == "panel":
                last = torch.full_like(cmd.library.clip_start, -1)
                last.scatter_reduce_(0, ids, torch.where(cmd.contact, frames, -1), reduce="amax")
                self.withdraw = (frames > last[ids]).float()
            if task == "jug":
                self.support = ((cmd.local_frame.float() - 300) / 80).clamp(0, 1)
        self.ref_points = in_object(self.fk(cmd.hand[:, :22]), self.ref_wrists, obj)
        # For pinches, use the demonstrated object-relative thumb/index midpoint.
        self.centre = self.ref_points[:, 0, :2].mean(1, keepdim=True)

    @torch.no_grad()
    def in_simulation(self):
        c = self.cmd
        poses = read_body_poses(c, self.pose_indices, c.state_io.origins)
        if self.velocity_indices:
            v = c.robot_body_lin_vel_w[:, self.velocity_indices]
            omega = c.robot_body_ang_vel_w[:, self.velocity_indices]
            poses = torch.cat((poses, torch.cat((v, omega), -1).flatten(1)), -1)
        return self(c.state_io.read(), c.frame, poses, measured=True)

    def __call__(self, state, frame, poses, *, measured=False):
        scores = self.components(state, frame, poses)
        reward = (scores * self.base * torch.cat((self.weights.new_ones(1), self.weights))).sum(-1)
        if getattr(self, "feedback_actor", None) is not None:
            actor = self.feedback_actor
            # SuperMimic advances the command on reset. The current frame is the
            # target for this transition, matching the native body reward.
            if measured:
                # The sampler consumes post-step sensor readings from this environment.
                feedback = actor.sensor.read(self.cmd, state, poses[:, :7])
            else:
                feedback = actor.predict(actor.features(state, frame, poses[:, :7]))
            right = feedback[:, :3].amax(-1)
            slip = feedback[:, 8:].square().mean(-1)
            quality = right * (1 - 0.4 * slip)
            if self.task == "jug":
                quality = quality * (1 - self.support[frame] * (1 - feedback[:, 3]))
            elif self.task == "panel":
                quality = feedback[:, 1] * (1 - feedback[:, [0, 2]].amax(-1))
            reward = reward + 0.35 * self.weights[0] * actor.active[frame] * quality
            if not measured:
                reward = reward - getattr(self, "correction_cost", 0.4) * actor.deviation
        return reward

    def components(self, state, frame, poses):
        c = self.cmd
        j = frame if self.feedback_actor is not None else c.next_frame[frame]
        pose_dim = 7 * len(self.pose_indices)
        wrists = poses[:, : 7 * self.nhands].reshape(len(frame), self.nhands, 7)
        obj = state[:, 71:78] if self.task == "panel" else state[:, HAND_END:]
        points = in_object(self.fk(state[:, CORE : CORE + 22]), wrists, obj)
        ref = self.ref_points[j]
        if self.task == "panel":
            return self.button(state, j, points[:, 0, 1], ref[:, 0, 1])
        velocities = poses[:, pose_dim:].reshape(len(frame), self.nhands, 6)
        wrist_motion = velocities[:, :, :3] + torch.linalg.cross(
            velocities[:, :, 3:], obj[:, None, :3] - wrists[:, :, :3]
        )
        retention = proximity(obj[:, None, 7:10] - wrist_motion, 0.20)
        right = grip_quality(points[:, 0], ref[:, 0], self.centre[j]) * (
            0.7 + 0.3 * retention[:, 0]
        )
        if self.task == "pedal":
            return self.disposal(state, j, poses[:, :pose_dim], right)
        return self.carry(state, j, points, ref, right, retention)

    def carry(self, state, j, points, ref, right, retention):
        c = self.cmd
        target = c.traj[j]
        obj = state[:, HAND_END:]
        position = proximity(obj[:, :3] - target[:, :3], 0.05)
        orientation = (obj[:, 3:7] * target[:, 3:7]).sum(-1).square().clamp(0, 1)
        active = self.active[j]
        goal = position * (0.5 + 0.5 * orientation)
        # Follow the demonstrated hand approach, then reward load retention.
        approach = self.approach[j] * proximity(points[:, 0].mean(1) - ref[:, 0].mean(1), 0.06)
        grip = right
        if self.task == "jug":
            support = self.support[j]
            left = proximity(points[:, 1] - ref[:, 1], 0.04).mean(-1) * (
                0.7 + 0.3 * retention[:, 1]
            )
            grip = torch.lerp(right, right * left, support)
            tilt = 2 * obj[:, 4:6].square().sum(-1)
            delivered = torch.sigmoid((tilt - 0.5) / 0.05) * position * right * left
        else:
            # A bag handle can be hooked with curled fingers, without a thumb pinch.
            grip = 0.5 * right + 0.5 * proximity(points[:, 0, 1:] - ref[:, 0, 1:], 0.025).mean(-1)
            height = obj[:, 2] - c.traj[self.start[j], 2]
            delivered = torch.sigmoid((height - 0.15) / 0.025) * grip
        contact = active * grip + 0.5 * approach
        motion = proximity(obj[:, 7:10] - target[:, 7:10], 0.25)
        progress = active * grip * (0.65 * goal + 0.35 * motion)
        return torch.stack(
            (
                goal * (1 - active + active * (0.6 + 0.4 * grip)),
                contact,
                progress,
                self.terminal[j] * delivered,
                self.terminal[j] * stability(state),
            ),
            -1,
        )

    def button(self, state, j, index, reference):
        travel = state[:, 78]
        target = self.cmd.traj[j, 0]
        error = travel - target
        # The key translates along the local panel X axis.
        offset = F.pad(error[:, None], (0, 2))
        near = proximity(index - reference - offset, 0.015)
        active = self.active[j]
        contact = (active + 0.5 * self.approach[j]) * near
        tracking = torch.exp(-(error / 0.002).square())
        pushed = torch.sigmoid((travel - 0.0035) / 0.0004)
        press = active * near * pushed * torch.sigmoid((0.00745 - travel) / 0.0004)
        rebound = self.withdraw[j] * torch.exp(-(travel / 0.0004).square())
        # Staying away from the panel without pressing must not earn a success bonus.
        outcome = press * tracking
        if getattr(self, "feedback_actor", None) is not None:
            # Reward a single transition through the reference press window.
            # Holding the key after that interval incurs a cost.
            commanded = (target > 0.0035).float()
            outcome = press * tracking * commanded
            outcome = outcome - (1 - commanded) * pushed * 0.35
        progress = active * near * tracking + 0.25 * rebound * near
        return torch.stack(
            (tracking, contact, progress, outcome, self.terminal[j] * stability(state)), -1
        )

    def disposal(self, state, j, poses, right):
        c, b = self.cmd, self.bin
        paper = state[:, HAND_END:]
        held = c.grasp[j].float()
        press = c.press[j].float()
        local = quat_apply_inverse(state[:, 74:78], paper[:, :3] - state[:, 71:74])
        tracking = (0.55 + 0.45 * held) * torch.exp(
            -((local - self.local_ref[j]) / 0.09).square().sum(-1)
        )
        relative = quat_apply_inverse(poses[:, 3:7], paper[:, :3] - poses[:, :3])
        retention = proximity(relative - b.reference_wrist_paper[j], 0.035)
        grip = 0.6 * right + 0.4 * retention
        align, touch, opened = b.pedal_rewards(state, poses[:, 7:14])
        contact = (held * grip + press * touch) / (held + press).clamp_min(1)
        mechanical = press * (0.2 * align + 0.2 * touch + 0.6 * touch * opened)
        mechanical = mechanical * (1 - 0.4 * held * (1 - grip))
        # Rotate the collision envelope into the measured bin frame.
        from supermimic.kinematics.rotations import matrix_from_quat, quat_mul
        from supermimic.world_model.state_spec import quat_apply_inverse_quat

        rotation = quat_mul(quat_apply_inverse_quat(state[:, 74:78]), paper[:, 3:7])
        span = matrix_from_quat(rotation).abs() @ b.paper_half_size
        clearance = (b.lower - local + span).relu() + (local + span - b.upper).relu()
        separation = relative.norm(dim=-1) - b.reference_carry_distance[j]
        released = ((separation - 0.015) / 0.045).clamp(0, 1)
        flight = (1 - held) * (self.local_ref[j, 2] > b.upper[2]).float()
        release = flight * torch.exp(-(clearance[:, :2] / 0.035).square().sum(-1))
        release = (
            release
            * (state[:, 79] / 0.65).clamp(0, 1)
            * released
            * (0.25 + 0.75 * (-paper[:, 9] / 0.25).clamp(0, 1))
        )
        still = torch.exp(-paper[:, 7:10].square().sum(-1) / 0.25)
        deposit = self.rest[j] * torch.exp(-(clearance / 0.025).square().sum(-1)) * still * released
        progress = mechanical + (1 - mechanical) * release / 3
        return torch.stack(
            (tracking, contact, progress, deposit, self.rest[j] * stability(state)), -1
        )
