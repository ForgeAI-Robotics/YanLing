"""Measure actual forward foot placements and support-foot motion."""

import mujoco
import torch
import warp as wp
from supermimic.kinematics.rotations import heading_quat, quat_apply


class StepAudit:
    def __init__(self, env, motion):
        self.env = env
        model = env.sim.mj_model
        self.feet = [model.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right")]
        self.floor = torch.as_tensor(
            model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE, device=env.device
        )
        self.owners = torch.as_tensor(model.geom_bodyid, device=env.device)
        if not bool(self.floor.any()):
            raise ValueError("One-step audit requires a ground plane")
        self.starts = motion.library.clip_start
        self.last = self.starts - 1
        self.alive = torch.ones_like(self.starts, dtype=torch.bool)
        self.active = self.alive.clone()
        self.before_pedal = self.alive.clone()
        shape = (len(self.starts), 2)
        self.floor_streak = torch.zeros(shape, dtype=torch.long, device=env.device)
        self.air_streak = torch.zeros_like(self.floor_streak)
        self.grounded = torch.zeros_like(self.floor_streak, dtype=torch.bool)
        self.have_stance = self.grounded.clone()
        self.pedal_streak = torch.zeros_like(self.starts)
        self.ground_steps = torch.zeros_like(self.floor_streak)
        self.post_pedal_steps = torch.zeros_like(self.floor_streak)
        self.last_xy = torch.zeros((*shape, 2), device=env.device)
        self.initial_xy = torch.zeros_like(self.last_xy)
        self.initial_heading = torch.zeros((len(self.starts), 2), device=env.device)
        self.left_excursion = torch.zeros(len(self.starts), device=env.device)
        self.right_longest_flight = torch.zeros_like(self.starts)
        self.pedal_move = torch.zeros_like(self.left_excursion)
        self.landing_frame = torch.full_like(self.starts, -1)

    def ground_contacts(self):
        data = self.env.sim.wp_data
        n = int(data.nacon.numpy()[0])
        a, b = wp.to_torch(data.contact.geom)[:n].long().clamp_min(0).unbind(-1)
        world = wp.to_torch(data.contact.worldid)[:n].long()
        active = (world >= 0) & (wp.to_torch(data.contact.dist)[:n] <= 0.0)
        hits = torch.zeros_like(self.floor_streak, dtype=torch.bool)
        for index, foot in enumerate(self.feet):
            match = active & (
                (self.floor[a] & (self.owners[b] == foot))
                | (self.floor[b] & (self.owners[a] == foot))
            )
            hits[world[match], index] = True
        return hits

    def observe(self, state, frame, pedal):
        self.alive.logical_and_(frame > self.last)
        self.active.copy_(self.alive & self.before_pedal)
        first = self.last < self.starts
        self.last.copy_(frame)
        xy = self.env.sim.data.xpos[:, self.feet, :2]
        self.initial_xy.copy_(torch.where(first[:, None, None], xy, self.initial_xy))
        self.last_xy.copy_(torch.where(first[:, None, None], xy, self.last_xy))
        direction = quat_apply(
            heading_quat(state[:, 3:7]), state.new_tensor([1.0, 0.0, 0.0]).expand(len(state), -1)
        )
        self.initial_heading.copy_(
            torch.where(first[:, None], direction[:, :2], self.initial_heading)
        )
        contact = self.ground_contacts()
        mask = self.alive[:, None]
        self.floor_streak.copy_(torch.where(mask & contact, self.floor_streak + 1, 0))
        self.air_streak.copy_(torch.where(mask & ~contact, self.air_streak + 1, 0))
        self.right_longest_flight.copy_(
            torch.where(
                self.active,
                torch.maximum(self.right_longest_flight, self.air_streak[:, 1]),
                self.right_longest_flight,
            )
        )
        arrived = (self.floor_streak >= 3) & (~self.grounded)
        forward = ((xy - self.last_xy) * self.initial_heading[:, None]).sum(-1)
        forward_landing = arrived & self.have_stance & (forward > 0.035)
        self.ground_steps.add_((forward_landing & self.before_pedal[:, None]).long())
        self.post_pedal_steps.add_((forward_landing & ~self.before_pedal[:, None]).long())
        self.last_xy.copy_(torch.where(arrived[:, :, None], xy, self.last_xy))
        self.have_stance.logical_or_(arrived)
        self.grounded.copy_((self.grounded & (self.air_streak < 4)) | arrived)
        excursion = (xy[:, 0] - self.initial_xy[:, 0]).norm(dim=-1)
        self.left_excursion.copy_(
            torch.where(
                self.alive, torch.maximum(self.left_excursion, excursion), self.left_excursion
            )
        )
        self.pedal_streak.copy_(torch.where(self.active & pedal, self.pedal_streak + 1, 0))
        landed = self.active & (self.pedal_streak >= 3)
        advance = ((xy[:, 1] - self.initial_xy[:, 1]) * self.initial_heading).sum(-1)
        self.pedal_move.copy_(torch.where(landed, advance, self.pedal_move))
        self.landing_frame.copy_(torch.where(landed, frame - self.starts - 2, self.landing_frame))
        self.before_pedal.logical_and_(~landed)

    def measures(self):
        for steps, after, slip, advance, flight, contact in zip(
            self.ground_steps.cpu().tolist(),
            self.post_pedal_steps.cpu().tolist(),
            self.left_excursion.cpu().tolist(),
            self.pedal_move.cpu().tolist(),
            self.right_longest_flight.cpu().tolist(),
            self.landing_frame.cpu().tolist(),
            strict=True,
        ):
            direct = (
                contact >= 0
                and advance >= 0.03
                and flight >= 4
                and not any(steps)
                and not any(after)
                and slip <= 0.060
            )
            yield {
                "left_forward_ground_steps": steps[0],
                "right_forward_ground_steps": steps[1],
                "additional_forward_steps_after_pedal": sum(after),
                "left_support_excursion_m": slip,
                "right_pedal_advance_m": advance,
                "right_swing_frames": flight,
                "first_sustained_pedal_contact_frame": contact,
                "one_forward_step_to_pedal": direct,
            }
