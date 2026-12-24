"""Evaluate actual O6 hand opening against the bin mouth."""

import torch
from supermimic.kinematics.rotations import quat_apply_inverse

from .environment import CORE
from .geometry import inner_bounds
from .reference_tracking import palm_offset_in_wrist, palm_position, simulation_wrist

RIGHT_FLEXORS = slice(7, 12)
OPEN_THRESHOLD = 0.50
CLOSED_THRESHOLD = 0.25
OPEN_CONFIRMATION_FRAMES = 3


def palm_over_mouth(local, low, high):
    return ((local[..., :2] >= low[:2]) & (local[..., :2] <= high[:2])).all(-1) & (
        local[..., 2] >= high[2]
    )


class PalmRelease:
    def __init__(self, motion, model):
        self.motion = motion
        self.starts = motion.library.clip_start
        frames = torch.arange(motion.library.num_frames, device=self.starts.device)
        last_hold = self.starts.new_full(self.starts.shape, -1)
        last_hold.scatter_reduce_(
            0, motion.library.frame_clip, torch.where(motion.grasp, frames, -1), reduce="amax"
        )
        if (last_hold < self.starts).any():
            raise ValueError("Every reference needs a closed-hand phase")
        self.closed = motion.hand[last_hold, RIGHT_FLEXORS]
        ends = motion.library.last_frame_of(self.starts)
        sample = (last_hold[:, None] + torch.arange(1, 31, device=frames.device)).minimum(
            ends[:, None]
        )
        delta = motion.hand[sample, RIGHT_FLEXORS] - self.closed[:, None]
        strongest = delta.square().sum(-1).argmax(-1)
        self.open_delta = delta[torch.arange(len(self.starts), device=frames.device), strongest]
        self.swing = self.open_delta.square().sum(-1)
        if (self.swing < 0.04).any():
            raise ValueError("Every reference needs measurable right-hand opening")
        self.palm_offset = self.closed.new_tensor(palm_offset_in_wrist(model))
        low, high = inner_bounds(model)
        self.low, self.high = self.closed.new_tensor(low), self.closed.new_tensor(high)
        self.seen_closed = torch.zeros_like(self.starts, dtype=torch.bool)
        self.detected = torch.zeros_like(self.seen_closed)
        self.streak = torch.zeros_like(self.starts)
        self.frame = torch.full_like(self.starts, -1)
        self.local = torch.zeros_like(self.closed[:, :3])
        self.preceded_by_pedal = torch.zeros_like(self.detected)
        self.lid_angle = torch.zeros_like(self.swing)

    def observe(self, state, frame, valid, opened, origins):
        angles = state[:, CORE + RIGHT_FLEXORS.start : CORE + RIGHT_FLEXORS.stop]
        openness = ((angles - self.closed) * self.open_delta).sum(-1) / self.swing
        palm = palm_position(simulation_wrist(self.motion, origins), self.palm_offset)
        local = quat_apply_inverse(state[:, 74:78], palm - state[:, 71:74])
        self.observe_opening(openness, frame - self.starts + 1, valid, opened, local, state[:, 79])

    def observe_opening(self, openness, frame, valid, opened, local, lid_angle):
        self.seen_closed |= valid & (openness <= CLOSED_THRESHOLD)
        candidate = valid & self.seen_closed & ~self.detected & (openness >= OPEN_THRESHOLD)
        first = candidate & (self.streak == 0)
        self.frame = torch.where(first, frame, self.frame)
        self.local = torch.where(first[:, None], local, self.local)
        self.preceded_by_pedal = torch.where(first, opened, self.preceded_by_pedal)
        self.lid_angle = torch.where(first, lid_angle, self.lid_angle)
        self.streak = torch.where(candidate, self.streak + 1, 0)
        self.detected |= self.streak >= OPEN_CONFIRMATION_FRAMES

    def aligned(self):
        return self.detected & palm_over_mouth(self.local, self.low, self.high)
