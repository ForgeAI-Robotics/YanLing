"""BONES-SEED actor and dynamics extensions for the pedal-and-paper task."""

import numpy as np
import torch
from supermimic.kinematics.rotations import (
    heading_quat,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    rot6d_from_quat,
    rotvec_from_quat,
)
from supermimic.world_model.dynamics import DynamicsMLP
from supermimic.world_model.state_spec import quat_apply_inverse_quat
from torch import nn

from .bin_dynamics import DELTAS, FEATURES, BinStateSpec, BinWorldModel, migrate_native_dynamics
from .ego_visibility import BODY_NAMES as EGO_BODIES
from .ego_visibility import EgoBinVisibility, read_body_poses
from .environment import BODY, CORE, HAND_END, HAND_JOINTS, HAND_SCALE
from .geometry import inner_bounds, paper_surface
from .pedal import (
    BIN_ACTOR_DIM,
    COMPACT_BIN_DIM,
    COMPACT_BIN_FIELDS,
    FIRST_LAYER,
    NATIVE_ACTOR_WIDTH,
    BinAwarePolicy,
    opening_reward,
)
from .reference_tracking import palm_offset_in_wrist, palm_position, phase_paper_position
from .support_slip import SupportSlip

HAND_MOTORS = 12
BODY_ACTIONS = 29
ACTION_DIM = BODY_ACTIONS + HAND_MOTORS
PAPER_FEATURES = 15
STATE_FEATURES = FEATURES + 2 * HAND_JOINTS + PAPER_FEATURES
STATE_DELTAS = DELTAS + 2 * HAND_JOINTS + 12
EXTRA_ACTOR_FEATURES = 2 * HAND_MOTORS + PAPER_FEATURES + HAND_MOTORS + 2
RIGHT_WRIST = "right_wrist_yaw_link"
RIGHT_ANKLE = "right_ankle_roll_link"


def paper_features(s):
    orientation = heading_quat(s[..., 3:7])
    paper = s[..., HAND_END:]
    rotation = quat_mul(quat_apply_inverse_quat(orientation), paper[..., 3:7])
    linear = quat_apply_inverse(orientation, paper[..., 7:10] - s[..., 36:39])
    return torch.cat(
        (
            quat_apply_inverse(orientation, paper[..., :3] - s[..., :3]),
            rot6d_from_quat(rotation),
            linear,
            quat_apply(rotation, paper[..., 10:13]) / 5,
        ),
        -1,
    )


class PaperStateSpec(BinStateSpec):
    def canonical(self, state, *, mask_objects=False):
        return torch.cat(
            (
                super().canonical(state, mask_objects=mask_objects),
                state[..., CORE : CORE + HAND_JOINTS],
                state[..., CORE + HAND_JOINTS : HAND_END] / 5,
                torch.zeros_like(paper_features(state)) if mask_objects else paper_features(state),
            ),
            -1,
        )

    def integrate(self, s, delta):
        base = super().integrate(s, delta[..., :DELTAS])
        dq, dv = delta[..., DELTAS : DELTAS + 2 * HAND_JOINTS].chunk(2, dim=-1)
        speed = s[..., CORE + HAND_JOINTS : HAND_END] + 2 * dv
        position = s[..., CORE : CORE + HAND_JOINTS] + self.dt * speed + 0.025 * dq
        p = s[..., HAND_END:]
        dp, dr, dv, dw = delta[..., DELTAS + 2 * HAND_JOINTS :].chunk(4, dim=-1)
        heading = heading_quat(s[..., 3:7])
        linear = p[..., 7:10] + quat_apply(heading, 0.4 * dv)
        angular = p[..., 10:13] + dw
        center = p[..., :3] + self.dt * linear + quat_apply(heading, 0.015 * dp)
        rotation = quat_normalize(
            quat_mul(p[..., 3:7], quat_from_rotvec(self.dt * angular + 0.04 * dr))
        )
        return torch.cat((base, position, speed, center, rotation, linear, angular), -1)

    def error_vector(self, prediction, actual):
        base = super().error_vector(prediction, actual)
        hand = prediction[..., CORE:HAND_END] - actual[..., CORE:HAND_END]
        q, dq = hand.chunk(2, dim=-1)
        p, a = prediction[..., HAND_END:], actual[..., HAND_END:]
        orientation = rotvec_from_quat(quat_mul(quat_apply_inverse_quat(a[..., 3:7]), p[..., 3:7]))
        return torch.cat(
            (
                base,
                q / 0.2,
                dq / 3,
                (p[..., :3] - a[..., :3]) / 0.06,
                orientation / 1.5,
                (p[..., 7:10] - a[..., 7:10]) / 0.7,
                (p[..., 10:13] - a[..., 10:13]) / 8,
            ),
            -1,
        )


class PaperPolicy(BinAwarePolicy):
    def __init__(self, cfg, geometry, *, compact_objects=False):
        self.compact_objects = compact_objects
        super().__init__(
            cfg, geometry, observation_dim=COMPACT_BIN_DIM if compact_objects else BIN_ACTOR_DIM
        )
        decoder = self.decoder.mlp.net
        extra = (
            EXTRA_ACTOR_FEATURES - (PAPER_FEATURES - 3) if compact_objects else EXTRA_ACTOR_FEATURES
        )
        decoder[0] = nn.Linear(decoder[0].in_features + extra, decoder[0].out_features)
        decoder[-1] = nn.Linear(decoder[-1].in_features, ACTION_DIM)
        self.release_ramp = None
        self.use_reference_residual = False
        self.anchor = None
        self.correct_grasp = False
        self.pedal_baseline = None
        self.recovery_anchor = None
        self.palm_alignment_anchor = None
        self.palm_alignment_limit = 0.35
        self.stable_task = False
        self.imagined_wrist_index = None

    def add_pedal_baseline(self, cfg, geometry, residual_limit):
        self.pedal_baseline = BinAwarePolicy(cfg, geometry, COMPACT_BIN_DIM).requires_grad_(False)
        self.pedal_residual_limit = residual_limit

    def add_frozen_anchor(self, cfg, geometry):
        self.anchor = PaperPolicy(
            cfg, geometry, compact_objects=self.compact_objects
        ).requires_grad_(False)

    def add_recovery_anchor(self, cfg, geometry, pedal_residual_limit):
        anchor = PaperPolicy(cfg, geometry, compact_objects=True)
        anchor.stable_task = True
        anchor.add_pedal_baseline(cfg, geometry, pedal_residual_limit)
        self.recovery_anchor = anchor.requires_grad_(False)

    def add_palm_alignment_anchor(
        self, cfg, geometry, pedal_residual_limit, *, alignment_limit=0.35
    ):
        anchor = PaperPolicy(cfg, geometry, compact_objects=True)
        anchor.stable_task = True
        anchor.add_recovery_anchor(cfg, geometry, pedal_residual_limit)
        self.palm_alignment_anchor = anchor.requires_grad_(False)
        self.palm_alignment_limit = alignment_limit

    @property
    def uses_palm_proxy(self):
        return any(
            policy is not None
            for policy in (self.pedal_baseline, self.recovery_anchor, self.palm_alignment_anchor)
        )

    @staticmethod
    def recovery_action(anchor_action, raw, age):
        gain = 0.25 * (age[..., None] / 12).clamp(0, 1)
        body = anchor_action[..., :BODY_ACTIONS] + gain * raw[..., :BODY_ACTIONS].tanh()
        return torch.cat((body, anchor_action[..., BODY_ACTIONS:]), dim=-1)

    @staticmethod
    def alignment_window(age):
        return ((age + 45.0) / 15.0).clamp(0.0, 1.0) * ((16.0 - age) / 10.0).clamp(0.0, 1.0)

    @staticmethod
    def palm_alignment_action(anchor_action, raw, age, arm_mask, alignment_limit=0.35):
        gain = alignment_limit * PaperPolicy.alignment_window(age[..., None]) * arm_mask
        body = anchor_action[..., :BODY_ACTIONS] + gain * raw[..., :BODY_ACTIONS].tanh()
        return torch.cat((body, anchor_action[..., BODY_ACTIONS:]), dim=-1)

    def set_anchor_phases(self, motion):
        frames = torch.arange(motion.library.num_frames, device=motion.grasp.device)
        starts = motion.library.clip_start
        ends = motion.library.last_frame_of(starts)
        last = [
            max(
                start,
                int(torch.where(motion.grasp[start : end + 1], frames[start : end + 1], 0).max()),
            )
            for start, end in zip(starts.tolist(), ends.tolist(), strict=True)
        ]
        release = frames.new_tensor(last)[motion.library.frame_clip]
        self.frames_after_grasp = frames - release
        self.right_arm = motion.paper.new_tensor(
            [name.startswith(("right_shoulder_", "right_elbow_", "right_wrist_")) for name in BODY]
        )

    def protect_grasp(self, motion):
        frames = torch.arange(motion.library.num_frames, device=motion.grasp.device)
        last_grasp = torch.where(motion.grasp, frames, -1).cummax(dim=0).values
        # Keep the validated hand pose while carrying the paper. Ramp learned
        # residuals back in over 120 ms after the reference asks for release.
        self.release_ramp = ((frames - last_grasp) / 6).clamp(0, 1)

    def task_object_observation(self, state, frame=None, wrist_pose=None):
        if self.compact_objects:
            heading = heading_quat(state[..., 3:7])
            paper_position = state[..., HAND_END : HAND_END + 3]
            if self.uses_palm_proxy:
                palm = palm_position(wrist_pose, self.palm_offset)
                paper_position = phase_paper_position(
                    paper_position, palm, self.motion.before_release[frame]
                )
            paper = quat_apply_inverse(heading, paper_position - state[..., :3])
        else:
            paper = paper_features(state)
        if getattr(self, "mask_actor", False):
            paper = torch.zeros_like(paper)
        return torch.cat((self.object_observation(state), paper), -1)

    def raw_task_action(self, obs, goal, objects, angle, speed, target, grasp, press):
        inputs = torch.cat((objects, angle, speed / 5, target, grasp, press), -1)
        return self(obs, goal, inputs)

    def reference_hand_position(self, raw, target, release_ramp):
        correction = 0.35 * raw[..., 35:].tanh()
        return torch.cat((target[..., :6], target[..., 6:] + correction * release_ramp), -1)

    def act_for_frame(self, obs, goal, state, frame, *, wrist_pose=None):
        motion = self.motion
        next_frame = motion.next_frame[frame]
        target = motion.hand[next_frame, :HAND_MOTORS]
        angle = state[..., CORE : CORE + HAND_MOTORS]
        speed = state[..., CORE + HAND_JOINTS : CORE + HAND_JOINTS + HAND_MOTORS]
        raw = self.raw_task_action(
            obs,
            goal,
            self.task_object_observation(state, frame, wrist_pose),
            angle,
            speed,
            target,
            motion.grasp[frame, None],
            motion.press[frame, None],
        )
        if self.palm_alignment_anchor is not None:
            base = self.palm_alignment_anchor.act_for_frame(
                obs, goal, state, frame, wrist_pose=wrist_pose
            )
            return self.palm_alignment_action(
                base, raw, motion.release_age[frame], self.alignment_arm, self.palm_alignment_limit
            )
        if self.recovery_anchor is not None:
            base = self.recovery_anchor.act_for_frame(
                obs, goal, state, frame, wrist_pose=wrist_pose
            )
            return self.recovery_action(base, raw, motion.recovery_age[frame])
        if self.anchor is not None:
            base = self.anchor.act_for_frame(obs, goal, state, frame)
            relative = self.frames_after_grasp[frame, None]
            arm = ((relative + 6) / 6).clamp(0, 1)
            recover = ((relative - 26) / 12).clamp(0, 1)
            arm_gate = 0.22 * arm
            right_residual = raw[..., 35:].tanh()
            hand_gate = (relative / 6).clamp(0, 1)
            right_action = base[..., 35:] + 0.20 * hand_gate * right_residual
            if self.correct_grasp:
                holding = motion.grasp[frame, None]
                arm_gate = torch.maximum(arm_gate, 0.08 * holding)
                # Keep the fingers in the reference's closed range. Allow a
                # little unloading so the grip can respond to excessive squeeze.
                reference = (motion.hand[frame, 7:12] - self.hand_default[7:]) / HAND_SCALE
                floor = reference - 0.035 / HAND_SCALE
                closed = base[..., 36:] + (0.12 / HAND_SCALE) * right_residual[..., 1:]
                closed = torch.maximum(closed, floor)
                closed = torch.minimum(closed, self.right_flexion_upper_action)
                holding_action = torch.cat((base[..., 35:36], closed), dim=-1)
                right_action = torch.where(holding, holding_action, right_action)
            body_gate = 0.12 * recover + arm_gate * self.right_arm
            return torch.cat(
                (
                    base[..., :BODY_ACTIONS] + body_gate * raw[..., :BODY_ACTIONS].tanh(),
                    base[..., BODY_ACTIONS:35],
                    right_action,
                ),
                dim=-1,
            )
        # Learn right-hand corrections. The idle left hand follows the clip.
        ramp = 1.0 if self.release_ramp is None else self.release_ramp[frame, None]
        position = self.reference_hand_position(raw, target, ramp)
        if self.stable_task:
            # Keep the closing posture while allowing small contact corrections.
            # Positive flexion means closing on the O6 asset.
            limited = (0.10 * raw[..., 36:].tanh()).clamp_min(-0.02)
            hold = torch.cat((target[..., :7], target[..., 7:] + limited), -1)
            position = torch.where(motion.before_release[frame, None], hold, position)
            position = position.clamp(min=self.hand_limits[:, 0], max=self.hand_limits[:, 1])
        hand = (position - self.hand_default) / HAND_SCALE
        body = raw[..., :BODY_ACTIONS]
        if self.pedal_baseline is not None:
            base = self.pedal_baseline.act_from_state(obs, goal, state)
            body = base + self.pedal_residual_limit * body.tanh()
        if self.use_reference_residual:
            body = self.reference_actions[next_frame] + 0.65 * body.tanh()
        return torch.cat((body, hand), -1)


class PaperWorldModel(BinWorldModel):
    def __init__(self, cfg, heads, device):
        super().__init__(cfg, heads, device)
        self.spec = PaperStateSpec(cfg.state_spec, device)
        self.dynamics = DynamicsMLP(
            feat_dim=STATE_FEATURES, act_dim=ACTION_DIM, out_dim=STATE_DELTAS, hidden=cfg.hidden
        ).to(device)

    def extra_imagination_reward(self, state, frame):
        return self.spec.dt * self.interaction_weight * self.objective(state, frame)

    def extra_imagination_reward_from_pose(self, state, frame, wrist_pose):
        reward = self.objective(state, frame, wrist_pose)
        return self.spec.dt * self.interaction_weight * reward


class InteractionObjective:
    def __init__(
        self,
        motion,
        *,
        grasp_safe=False,
        pedal_alignment=False,
        staged_reward=False,
        ego_camera=None,
        ego_visible_reward=0.25,
        ego_hidden_penalty=0.35,
        independent_pedal_reward=False,
        pedal_priority=False,
    ):
        self.motion = motion
        self.grasp_safe = grasp_safe
        self.independent_pedal_reward = independent_pedal_reward
        self.pedal_priority = pedal_priority
        self.pose_indices = ()
        if grasp_safe:
            wrist_index = motion.cfg.body_names.index(RIGHT_WRIST)
            self.pose_indices = (wrist_index,)
            frames = torch.arange(motion.library.num_frames, device=motion.paper.device)
            ref = motion.library.bodies(frames)
            self.reference_wrist_paper = quat_apply_inverse(
                ref.quat_w[:, wrist_index],
                motion.paper[:, :3] - ref.pos_w[:, wrist_index],
            )
        self.pedal_alignment = pedal_alignment
        model = motion._env.sim.mj_model
        if pedal_alignment:
            self.pose_indices += (motion.cfg.body_names.index(RIGHT_ANKLE),)
            geom = model.geom("robot/right_foot4_collision")
            to_tensor = motion.paper.new_tensor
            self.sole_center = to_tensor(geom.pos.copy())
            self.sole_radius = float(geom.size[0])
            self.sole_axis = to_tensor((0.0, 0.0, 1.0))
            self.sole_axis = quat_apply(to_tensor(geom.quat.copy()), self.sole_axis)
            self.sole_half = float(geom.size[1])
            self.pedal_pivot = to_tensor(model.body("bin/pedal").pos.copy())
            pedal = model.geom("bin/pedal_geom")
            self.pedal_top = to_tensor(pedal.pos.copy())
            self.pedal_top[2] += float(pedal.size[2])
            self.pedal_half = to_tensor(pedal.size[:2].copy())
        self.ego = None
        if ego_camera is not None:
            self.ego = EgoBinVisibility(ego_camera, model, motion.paper)
            self.ego_pose_offset = 7 * len(self.pose_indices)
            self.pose_indices += tuple(motion.cfg.body_names.index(name) for name in EGO_BODIES)
            self.ego_gain = ego_visible_reward
            self.ego_penalty = ego_hidden_penalty
            self.ego_totals = motion.paper.new_zeros(4)
        low, high = inner_bounds(model)
        self.lower = motion.paper.new_tensor(low)
        self.upper = motion.paper.new_tensor(high)
        self.staged_reward = staged_reward
        if staged_reward:
            self.weights = motion.paper.new_ones(4)
            surface = paper_surface(model)
            self.paper_half_size = motion.paper.new_tensor(np.abs(surface).max(axis=0))
            last_grasp = torch.where(motion.grasp, frames, -1).cummax(dim=0).values
            first = motion.library.clip_start[motion.library.frame_clip]
            self.reference_carry_distance = self.reference_wrist_paper[
                last_grasp.maximum(first)
            ].norm(dim=-1)

    def in_simulation(self):
        motion = self.motion
        state = motion.state_io.read()
        poses = (
            read_body_poses(motion, self.pose_indices, motion.state_io.origins)
            if self.pose_indices
            else None
        )
        ego = None
        if self.ego is not None:
            ego = self.ego.measure(state, poses[..., self.ego_pose_offset :])
            self.record_visibility(ego[1], motion.press[motion.next_frame[motion.frame]])
        return self(state, motion.frame, poses, ego=ego)

    @torch.no_grad()
    def record_visibility(self, visible, press):
        self.ego_totals += torch.stack(
            (
                visible.sum(),
                (visible & press).sum(),
                press.sum(),
                visible.new_ones((), dtype=torch.long) * visible.numel(),
            )
        )

    def collect_visibility(self):
        visible, visible_on_press, press, total = self.ego_totals.tolist()
        self.ego_totals.zero_()
        if not total:
            return {}
        fraction = visible / total
        metrics = {
            "bin_visible_fraction": fraction,
            "bin_hidden_fraction": 1 - fraction,
            "signed_reward": self.ego_gain * fraction - self.ego_penalty * (1 - fraction),
            "samples": int(total),
        }
        if press:
            metrics["press_visible_fraction"] = visible_on_press / press
        return metrics

    def pedal_distances(self, state, ankle_pose):
        angle = state[..., 78]
        zero = torch.zeros_like(angle)
        rotation = torch.stack(((angle / 2).cos(), (angle / 2).sin(), zero, zero), -1)
        bin_rotation = state[..., 74:78]
        pedal_rotation = quat_mul(bin_rotation, rotation)
        top = self.pedal_pivot + quat_apply(rotation, self.pedal_top.expand_as(state[..., 71:74]))
        top = state[..., 71:74] + quat_apply(bin_rotation, top)
        ankle_rotation = ankle_pose[..., 3:7]
        shoe = ankle_pose[..., :3] + quat_apply(
            ankle_rotation, self.sole_center.expand_as(ankle_pose[..., :3])
        )
        axis = quat_apply_inverse(
            pedal_rotation,
            quat_apply(ankle_rotation, self.sole_axis.expand_as(ankle_pose[..., :3])),
        )
        center = quat_apply_inverse(pedal_rotation, shoe - top)
        # Project the center of the pedal onto the sole capsule segment.
        along = -(center[..., :2] * axis[..., :2]).sum(-1) / axis[..., :2].square().sum(
            -1
        ).clamp_min(0.05)
        along = along.clamp(-self.sole_half, self.sole_half)
        nearest = center + along[..., None] * axis
        return nearest[..., :2], nearest[..., 2] - self.sole_radius

    def pedal_rewards(self, state, ankle_pose):
        xy, vertical = self.pedal_distances(state, ankle_pose)
        lateral = (xy / (0.75 * self.pedal_half)).square().sum(-1)
        alignment = (1 + lateral).reciprocal()
        contact = alignment / (1 + (vertical / 0.025).square())
        # A predicted lid opening also needs pedal travel and a near-top foot.
        physical_opening = torch.minimum(
            state[..., 78] / (0.65 / 6.25), state[..., 79] / 0.65
        ).clamp(0, 1)
        return alignment, contact, physical_opening

    def priority_pedal_reward(self, state, ankle_pose, goal):
        motion = self.motion
        lead = motion.first_press[motion.library.frame_clip[goal]] - goal
        approach = (1.0 - lead / 55.0).clamp(0, 1) * (lead > 0)
        press = motion.press[goal]
        xy, z = self.pedal_distances(state, ankle_pose)
        planar = (1 + (xy / 0.12).square().sum(-1)).reciprocal()
        reach = planar / (1 + ((z - 0.04) / 0.12).square())
        contact = planar / (1 + (z / 0.06).square())
        pedal_travel = (state[..., 78] / (0.65 / 6.25)).clamp(0, 1)
        lid_travel = (state[..., 79] / 0.65).clamp(0, 1)
        return 2.0 * approach * reach + press * (
            1.2 * planar + 0.8 * contact + contact * (2.0 * pedal_travel + 3.0 * lid_travel)
        )

    def __call__(self, state, frame, poses=None, *, ego=None):
        cmd = self.motion
        goal = cmd.next_frame[frame]
        held = cmd.grasp[goal].float()
        press = cmd.press[goal].float()
        paper = state[..., HAND_END:]
        reference = cmd.paper[goal]
        bin_pose = cmd.poses[cmd.library.frame_clip[goal]]
        local = quat_apply_inverse(state[..., 74:78], paper[..., :3] - state[..., 71:74])
        target = quat_apply_inverse(bin_pose[..., 3:7], reference[..., :3] - bin_pose[..., :3])
        error = (local - target).square().sum(-1)
        tracking = (held + 0.55 * (1 - held)) * torch.exp(-error / (0.09**2))
        fingers = state[..., CORE + 6 : CORE + 12]
        hand_tracking = torch.exp(-(fingers - cmd.hand[goal, 6:12]).square().mean(-1) / (0.22**2))
        opening = opening_reward(state[..., 79], cmd.hinges[goal, 1]) * press
        rest_phase = (
            ~cmd.grasp[goal]
            & (target > self.lower).all(-1)
            & (target < self.upper).all(-1)
            & (reference[..., 7:10].square().sum(-1) < 0.25)
        )
        margin = 0.03
        outside = (self.lower + margin - local).relu() + (local - self.upper + margin).relu()
        still = torch.exp(-paper[..., 7:10].square().sum(-1) / 0.25)
        deposit = rest_phase * torch.exp(-outside.square().sum(-1) / 0.05**2) * still
        grasp = 0.0
        pedal_reward = 0.0
        if poses is not None and self.grasp_safe:
            wrist_pose = poses[..., :7]
            relative = quat_apply_inverse(
                wrist_pose[..., 3:7], paper[..., :3] - wrist_pose[..., :3]
            )
            displacement = (relative - self.reference_wrist_paper[goal]).square().sum(-1)
            quality = (1 + displacement / (0.035**2)).reciprocal()
            # During the press phase, score pedal mechanics independently when requested.
            gate = 1.0 if self.independent_pedal_reward else held * quality
            opening = opening * gate
            grasp = -1.5 * held * (1 - quality)
            # Track the reference fingers more closely only during the grasp.
            hand_error = (fingers - cmd.hand[goal, 6:12]).square().mean(-1)
            tighter = torch.exp(-hand_error / (0.06**2))
            hand_tracking = torch.where(held.bool(), tighter, hand_tracking)
            if self.pedal_alignment:
                if self.pedal_priority:
                    pedal_reward = self.priority_pedal_reward(state, poses[..., 7:14], goal)
                    opening = 0.0
                else:
                    alignment, contact, pressed = self.pedal_rewards(state, poses[..., 7:14])
                    opening = press * contact * pressed * gate
                    pedal_reward = press * (0.35 * alignment + 0.45 * contact) + 0.9 * opening
        ego_reward = 0.0
        if self.ego is not None and poses is not None:
            if ego is None:
                ego = self.ego.measure(state, poses[..., self.ego_pose_offset :])
            score, visible = ego
            # Use the same threshold in physics and imagination while retaining
            # the smooth projection margin as the imagined gradient.
            value = visible.to(score.dtype) + (score - score.detach())
            ego_reward = self.ego_gain * value - self.ego_penalty * (1 - value)
        if not self.staged_reward:
            return (
                0.7 * opening
                + 0.8 * tracking
                + 0.25 * hand_tracking
                + deposit
                + grasp
                + pedal_reward
                + ego_reward
            )

        # Use the rotated collision envelope when scoring full containment.
        orientation = quat_apply_inverse_quat(state[..., 74:78])
        relative_paper = quat_mul(orientation, paper[..., 3:7])
        span = matrix_from_quat(relative_paper).abs() @ self.paper_half_size
        clearance = (self.lower - (local - span)).relu() + ((local + span) - self.upper).relu()
        lateral = clearance[..., :2].square().sum(-1)
        flight = (~held.bool()) & (target[..., 2] > self.upper[2])
        over_mouth = torch.exp(-lateral / 0.035**2)
        lid_ready = (state[..., 79] / 0.65).clamp(0, 1)
        separation = relative.norm(dim=-1) - self.reference_carry_distance[goal]
        released = ((separation - 0.015) / 0.045).clamp(0, 1)
        descent = 0.25 + 0.75 * (-paper[..., 9] / 0.25).clamp(0, 1)
        release = flight * over_mouth * lid_ready * released * descent
        deposit = rest_phase * torch.exp(-clearance.square().sum(-1) / 0.025**2) * still * released
        upright = (1 - 2 * state[..., 4:6].square().sum(-1)).clamp(0, 1)
        steady = torch.exp(
            -state[..., 36:39].square().sum(-1) / 0.25**2
            - state[..., 39:42].square().sum(-1) / 0.55**2
        )
        stand = rest_phase * upright * steady * (state[..., 2] / 0.65).clamp(0, 1)
        hand_score = 0.25 * hand_tracking + grasp
        if hasattr(self, "course_palm_offset"):
            # Credit alignment during the release window, with continuous hinge feedback.
            palm = palm_position(poses[..., :7], self.course_palm_offset)
            point = quat_apply_inverse(state[..., 74:78], palm - state[..., 71:74])
            margin = 0.015
            distance = (self.lower[:2] + margin - point[..., :2]).relu() + (
                point[..., :2] - self.upper[:2] + margin
            ).relu()
            inside = torch.exp(-distance.square().sum(-1) / 0.04**2)
            height = torch.sigmoid((point[..., 2] - self.upper[2]) / 0.025)
            age = cmd.release_age[goal]
            window = ((age >= -3) & (age <= 10)).float()
            # Separate the pre-release reach from clearance to open.
            ready = torch.sigmoid((state[..., 79] - 0.65) / 0.07)
            release = release + window * (
                inside * height * (0.4 + 1.6 * ready) - released * (1 - ready)
            )
        press_score = 0.7 * opening + pedal_reward
        hand_weight, stand_weight = (0.35, 0.25) if self.pedal_priority else (1.0, 0.6)
        return (
            0.8 * tracking
            + self.weights[0] * hand_weight * hand_score
            + self.weights[1] * press_score
            + self.weights[2] * (0.5 * release + 2 * deposit)
            + self.weights[3] * stand_weight * stand
            + ego_reward
        )


class UprightTaskObjective(InteractionObjective):
    def __init__(
        self,
        motion,
        support_slip_weight=0.0,
        *,
        independent_pedal_reward=False,
        pedal_priority=False,
        balance_recovery=False,
        palm_alignment=False,
    ):
        super().__init__(
            motion,
            grasp_safe=True,
            pedal_alignment=True,
            staged_reward=True,
            independent_pedal_reward=independent_pedal_reward,
            pedal_priority=pedal_priority,
        )
        self.standing_height = motion.library.ref(motion.library.clip_start).root_pos_w[:, 2]
        self.support_slip_weight = support_slip_weight
        self.balance_recovery = balance_recovery
        self.palm_alignment = palm_alignment
        if palm_alignment:
            self.release_palm_offset = motion.paper.new_tensor(
                palm_offset_in_wrist(motion._env.sim.mj_model)
            )
        self.slip = SupportSlip(motion) if support_slip_weight else None
        self.velocity_indices = self.slip.indices if self.slip is not None else ()
        if self.slip is not None:
            self.pose_indices += self.slip.indices

    def in_simulation(self):
        if self.slip is None:
            return super().in_simulation()
        motion = self.motion
        state = motion.state_io.read()
        origins = motion.state_io.origins
        task_poses = read_body_poses(motion, self.pose_indices[:2], origins)
        soles, velocities = self.slip.simulation_features(origins)
        return self(state, motion.frame, torch.cat((task_poses, soles, velocities), -1))

    def __call__(self, state, frame, poses=None, *, ego=None):
        result = super().__call__(state, frame, poses, ego=ego)
        if self.slip is not None:
            result = result - self.support_slip_weight * self.slip.penalty(
                frame, poses[..., 14:28], poses[..., 28:40]
            )
        ref = self.motion.library.ref(self.motion.next_frame[frame])
        floor = self.standing_height[self.motion.library.frame_clip[frame]] - 0.045
        height_error = ((floor - state[..., 2]) / 0.06).clamp(0, 3)
        ref_angular = quat_apply_inverse(ref.root_quat_w, ref.root_ang_vel_w)
        horizontal_spin = state[..., 39:41] - ref_angular[..., :2]
        tilt = state[..., 4:6].square().sum(-1)
        ref_tilt = ref.root_quat_w[..., 1:3].square().sum(-1)
        excessive_tilt = ((tilt - ref_tilt - 0.01) / 0.025).clamp(0, 3)
        if self.palm_alignment:
            goal = self.motion.next_frame[frame]
            age = self.motion.release_age[goal]
            palm = palm_position(poses[..., :7], self.release_palm_offset)
            local = quat_apply_inverse(state[..., 74:78], palm - state[..., 71:74])
            xy = (self.lower[:2] + 0.01 - local[..., :2]).relu()
            xy = xy + (local[..., :2] - self.upper[:2] + 0.01).relu()
            below = (self.upper[2] + 0.03 - local[..., 2]).relu()
            closeness = (
                1.0 + xy.square().sum(-1) / 0.05**2 + below.square() / 0.05**2
            ).reciprocal()
            result = result + 4.0 * PaperPolicy.alignment_window(age) * closeness
        if self.balance_recovery:
            age = self.motion.recovery_age[self.motion.next_frame[frame]]
            settle = ((age - 20.0) / 20.0).clamp(0, 1)
            linear = state[..., 36:39].square().sum(-1)
            angular = state[..., 39:42].square().sum(-1)
            result = result + settle * (
                1.8 * torch.exp(-linear / 0.20**2)
                + 2.4 * torch.exp(-angular / 0.40**2)
                + 0.6 * (1.0 - 2.0 * tilt).clamp(0.0, 1.0)
            )
        return (
            result
            - 0.55 * height_error.square()
            - 0.15 * excessive_tilt.square()
            - 0.04 * horizontal_spin.square().sum(-1).clamp(max=9)
        )


def migrate_weights(trainer, checkpoint):
    """Keep old G1/bin behavior and start the new observation/residual paths at zero."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    migrate_task_weights(trainer, saved)
    return saved["iteration"]


def migrate_task_weights(trainer, saved, *, include_critic=True):
    modules = {"policy": trainer.policy, "wm": trainer.wm}
    if include_critic:
        modules["critic"] = trainer.critic
    for key, module in modules.items():
        weights = module.state_dict()
        for name, old in saved[key].items():
            new = weights[name]
            if new.shape == old.shape:
                new.copy_(old)
                continue
            new.zero_()
            if key == "policy":
                if "net.0.weight" in name and "decoder" in name:
                    new[:, : old.shape[1]] = old
                elif name.startswith("decoder.") and old.shape[0] == BODY_ACTIONS:
                    new[:BODY_ACTIONS] = old
                else:
                    raise ValueError(f"Unexpected policy tensor {name}")
            elif key == "critic" and name == "mlp.net.0.weight":
                new[:, :FEATURES] = old[:, :FEATURES]
                new[:, STATE_FEATURES:] = old[:, FEATURES:]
            elif key == "wm" and name == "dynamics.mlp.net.0.weight":
                new[:, :FEATURES] = old[:, :FEATURES]
                new[:, STATE_FEATURES : STATE_FEATURES + BODY_ACTIONS] = old[
                    :, FEATURES : FEATURES + BODY_ACTIONS
                ]
                new[:, STATE_FEATURES + ACTION_DIM :] = old[:, FEATURES + BODY_ACTIONS :]
            elif key == "wm" and old.shape[0] == DELTAS:
                new[:DELTAS] = old
            else:
                raise ValueError(f"Unexpected {key} tensor {name}")
        module.load_state_dict(weights)


def migrate_compact_weights(trainer, saved):
    """Initialize the same task with compatible actor columns and privileged dynamics."""
    if saved["config"].get("bin_actor_observation_dim") == COMPACT_BIN_DIM:
        if saved["policy"][FIRST_LAYER].shape[1] != NATIVE_ACTOR_WIDTH + COMPACT_BIN_DIM:
            raise ValueError("Compact pedal checkpoint has incompatible actor inputs")
        migrate_task_weights(trainer, saved, include_critic=False)
        if trainer.policy.pedal_baseline is not None:
            trainer.policy.pedal_baseline.load_state_dict(saved["policy"])
            layer = trainer.policy.decoder.mlp.net[-1]
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.zero_()
        return
    if saved["config"].get("anchor_checkpoint") or saved["config"].get("compact_objects"):
        raise ValueError("Expected a non-anchored full-observation paper actor source")
    weights = saved["policy"]
    old = weights[FIRST_LAYER]
    if old.shape[1] == NATIVE_ACTOR_WIDTH:
        target = trainer.policy.state_dict()
        for name, value in weights.items():
            dest = target[name]
            if dest.shape == value.shape:
                dest.copy_(value)
            elif name == FIRST_LAYER:
                dest.zero_()
                dest[:, :NATIVE_ACTOR_WIDTH] = value
            elif (
                name.startswith("decoder.")
                and value.shape[0] == BODY_ACTIONS
                and dest.shape[0] == ACTION_DIM
            ):
                dest.zero_()
                dest[:BODY_ACTIONS] = value
            else:
                raise ValueError(f"Unexpected native actor tensor {name}: {value.shape}")
        trainer.policy.load_state_dict(target)
        migrate_native_dynamics(trainer, saved, STATE_FEATURES, ACTION_DIM, STATE_DELTAS)
        return
    old_objects = BIN_ACTOR_DIM + PAPER_FEATURES
    other_features = EXTRA_ACTOR_FEATURES - PAPER_FEATURES
    base = old.shape[1] - old_objects - other_features
    columns = [
        *range(base),
        *(base + i for i in COMPACT_BIN_FIELDS),
        *range(base + BIN_ACTOR_DIM, base + BIN_ACTOR_DIM + 3),
        *range(base + old_objects, old.shape[1]),
    ]
    trainer.policy.load_state_dict({**weights, FIRST_LAYER: old[:, columns]})
    trainer.wm.load_state_dict(saved["wm"])
    trainer.critic.load_state_dict(saved["critic"])
