"""Object-relative wrist pose and motion preview shared by contact policies."""

import torch
from supermimic.kinematics.rotations import (
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    rot6d_from_quat,
)
from supermimic.world_model.state_spec import quat_apply_inverse_quat

from .environment import HAND_END
from .reference_tracking import RIGHT_WRIST, simulation_wrist


def relative_geometry(obj, target):
    """Positions (decimetres) and orientations of target poses in the current object frame."""
    rotation = obj[:, None, 3:7].expand_as(target[..., 3:7])
    delta = quat_apply_inverse(rotation, target[..., :3] - obj[:, None, :3])
    orientation = quat_mul(quat_apply_inverse_quat(rotation), target[..., 3:7])
    return torch.cat((10 * delta, rot6d_from_quat(orientation)), -1).flatten(1)


class RelativePoseInputs:
    """Augment adapter inputs with measured wrist pose and a 10-command reference preview."""

    uses_relative_pose = True
    extra_dim = 11 * 9

    def bind_relative(self, cmd):
        self.imagined_wrist_index = cmd.cfg.body_names.index(RIGHT_WRIST)
        traj = cmd.paper if hasattr(cmd, "paper") else cmd.traj
        frames = torch.arange(len(traj), device=cmd.device)
        end = cmd.library.last_frame_of(frames)
        indices = torch.minimum(frames[:, None] + torch.arange(10, device=cmd.device), end[:, None])
        self.button = getattr(self, "task", None) == "panel"
        if self.button:
            # Actual and target travel use the same fixture origin and orientation.
            self.preview = traj[indices, 0]
        else:
            self.preview = traj[indices, :7]

    def relative_pose(self, state, frame, wrist_pose):
        if wrist_pose is None:
            cmd = self.motion
            if len(frame) != cmd._env.num_envs:
                raise ValueError("Predicted wrist is required for imagination")
            wrist_pose = simulation_wrist(cmd, cmd._env.scene.env_origins)
        if self.button:
            quat = state[:, 74:78]
            axis = quat_apply(quat, quat.new_tensor([1.0, 0.0, 0.0]).expand(len(frame), 3))
            p = state[:, 71:74] + axis * state[:, 78:79]
            obj = torch.cat((p, quat), -1)
            wrist = relative_geometry(obj, wrist_pose[:, None])
            travel = (self.preview[frame] - state[:, 78:79]) * 10
            zeros = torch.zeros_like(travel)
            ones = torch.ones_like(travel)
            delta = torch.stack((travel, zeros, zeros, ones, zeros, zeros, ones, zeros, zeros), -1)
            return torch.cat((wrist, delta.flatten(1)), dim=1)
        targets = torch.cat((wrist_pose[:, None], self.preview[frame]), dim=1)
        return relative_geometry(state[:, HAND_END : HAND_END + 7], targets)
