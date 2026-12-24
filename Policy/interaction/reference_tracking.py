"""Robot-only tracking reward and phase-aware paper observation."""

import mujoco
import torch
from supermimic.kinematics.rotations import quat_apply

from .environment import CORE, HAND_JOINTS

RIGHT_WRIST = "right_wrist_yaw_link"


def palm_offset_in_wrist(model):
    """Use the O6 palm body inertial center in the G1 wrist frame."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    wrist = model.body(f"robot/{RIGHT_WRIST}").id
    palm = model.body("robot/right_o6_hand_base_link").id
    rotation = data.xmat[wrist].reshape(3, 3)
    palm_center = data.xpos[palm] + data.xmat[palm].reshape(3, 3) @ model.body_ipos[palm]
    return rotation.T @ (palm_center - data.xpos[wrist])


def palm_position(wrist_pose, offset):
    return wrist_pose[..., :3] + quat_apply(
        wrist_pose[..., 3:7], offset.expand_as(wrist_pose[..., :3])
    )


def phase_paper_position(paper, palm, before_release):
    return torch.where(before_release[..., None], palm, paper)


def simulation_wrist(motion, origins):
    wrist = motion.cfg.body_names.index(RIGHT_WRIST)
    return torch.cat(
        (motion.robot_body_pos_w[:, wrist] - origins, motion.robot_body_quat_w[:, wrist]), -1
    )


class MotionTrackingObjective:
    """Add joint tracking to the stock body-link tracking rewards."""

    ego = None

    def __init__(self, motion):
        self.motion = motion
        self.pose_indices = (motion.cfg.body_names.index(RIGHT_WRIST),)

    def __call__(self, state, frame, poses=None):
        cmd = self.motion
        target = cmd.library.ref(frame)
        body_error = (state[..., 7:36] - target.joint_pos).square().mean(-1)
        fingers = state[..., CORE + 6 : CORE + 12]
        hand_error = (fingers - cmd.hand[frame, 6:12]).square().mean(-1)
        speeds = state[..., CORE + HAND_JOINTS + 6 : CORE + HAND_JOINTS + 12]
        speed_error = (
            (speeds - cmd.hand[frame, HAND_JOINTS + 6 : HAND_JOINTS + 12]).square().mean(-1)
        )
        return (
            0.8 * torch.exp(-body_error / 0.20**2)
            + 0.55 * torch.exp(-hand_error / 0.18**2)
            + 0.15 * torch.exp(-speed_error / 1.5**2)
        )

    def in_simulation(self):
        return self(self.motion.state_io.read(), self.motion.frame)


def measure_motion(state, body_pos, body_quat, ref, ref_bodies, hand, palm_offset, wrist, ankle):
    """Per-frame joint errors and absolute tracking in the simulator-world frame."""
    body = (state[..., 7:36] - ref.joint_pos).square().mean(-1).sqrt()
    hand = (state[..., CORE : CORE + 12] - hand[..., :12]).square().mean(-1).sqrt()
    link_dist = (body_pos - ref_bodies.pos_w).norm(dim=-1)
    root = (state[..., :3] - ref.root_pos_w).norm(dim=-1)
    root_angle = 2 * (state[..., 3:7] * ref.root_quat_w).sum(-1).abs().clamp(max=1.0).acos()
    wrist_pose = torch.cat((body_pos[..., wrist, :], body_quat[..., wrist, :]), -1)
    ref_pose = torch.cat((ref_bodies.pos_w[..., wrist, :], ref_bodies.quat_w[..., wrist, :]), -1)
    palm = (palm_position(wrist_pose, palm_offset) - palm_position(ref_pose, palm_offset)).norm(
        dim=-1
    )
    link = link_dist.mean(-1)
    foot = link_dist[..., ankle]
    normalized = torch.stack(
        (
            body / 0.20,
            hand / 0.18,
            link / 0.10,
            root / 0.12,
            root_angle / 0.25,
            palm / 0.10,
            foot / 0.06,
        ),
        -1,
    )
    similarity = (1 - normalized / (1 + normalized)).mean(-1)
    return torch.stack(
        (
            similarity,
            body.rad2deg(),
            hand.rad2deg(),
            link * 100,
            root * 100,
            root_angle.rad2deg(),
            palm * 100,
            foot * 100,
        ),
        -1,
    )
