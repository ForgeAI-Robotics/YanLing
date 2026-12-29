"""Native trainer and observation binding for 41-motor interaction policies."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from supermimic.config import TrainConfig
from supermimic.training import loop

from .bin_dynamics import PedalTrainer
from .environment import BODY, HAND_SCALE, MOTORS, build_env
from .reference_tracking import (
    RIGHT_WRIST,
    palm_offset_in_wrist,
    simulation_wrist,
)


@dataclass
class FullTaskConfig(TrainConfig):
    algorithm: Literal["world"] = "world"
    response_course: bool = False
    mask_actor: bool = False
    mask_dynamics: bool = False
    source_checkpoint: Path | None = None
    compact_objects: bool = True
    adaptive_reward: bool = True
    reward_profile: str = "contact-v1"
    interaction_weight: float = 1.0
    policy_delay_updates: int = 0
    grasp_safe: bool = False
    pedal_alignment: bool = False


class FullTaskTrainer(PedalTrainer):
    @torch.no_grad()
    def act(self, obs):
        objective = self.command.objective
        if (
            objective.ego is not None
            and self.iteration > 0
            and self.iteration % self.cfg.schedule.log_interval == 0
        ):
            metrics = objective.collect_visibility()
            if self.is_main and metrics:
                for name, value in metrics.items():
                    self.writer.add_scalar(f"ego/{name}", value, self.iteration)
                with (self.log_dir / "ego_visibility.jsonl").open("a") as logfile:
                    logfile.write(json.dumps(dict(iteration=self.iteration, **metrics)) + "\n")
        wrist = (
            simulation_wrist(self.command, self.state_io.origins)
            if self.policy.uses_palm_proxy
            else None
        )
        return self.policy.act_for_frame(
            obs["policy"], obs["goal"], self.state_io.read(), self.command.frame, wrist_pose=wrist
        )


class FullTaskHeads(loop.AnalyticHeads):
    def __init__(self, fk, tracked, anchor, root, limits, default, *, env_factory):
        robot = env_factory.env.scene["robot"]
        ids = robot.find_joints(BODY, preserve_order=True)[0]
        super().__init__(fk, tracked, anchor, root, limits[ids], default[ids])
        if env_factory.stable_task:
            self.reward_cfg.w_action_rate = -0.18


class EnvFactory:
    def __init__(
        self,
        weight,
        body_perturbations,
        stable_task=False,
        pedal_priority=False,
        palm_alignment=False,
    ):
        self.weight = weight
        self.body_perturbations = body_perturbations
        self.stable_task = stable_task
        self.pedal_priority = pedal_priority
        self.palm_alignment = palm_alignment
        self.env = None

    def __call__(self, args, device):
        self.env = build_env(
            args,
            device,
            reward_weight=self.weight,
            body_perturbations=self.body_perturbations,
            action_rate_weight=-0.18 if self.stable_task else -0.1,
            carry_reset_with_palm=self.stable_task,
            pedal_reset_fraction=0.25 if self.pedal_priority else 0.0,
            release_reset_fraction=0.25 if self.palm_alignment else 0.0,
        )
        return self.env


def bind_policy(policy, env, command):
    policy.motion = command
    if getattr(policy, "uses_relative_pose", False):
        policy.bind_relative(command)
    if hasattr(policy, "bind_feedback"):
        policy.bind_feedback(command)
    robot = env.scene["robot"]
    ids = robot.find_joints(MOTORS, preserve_order=True)[0]
    policy.hand_default = robot.data.default_joint_pos[0, ids].clone()
    if policy.uses_palm_proxy:
        policy.palm_offset = policy.hand_default.new_tensor(palm_offset_in_wrist(env.sim.mj_model))
        policy.imagined_wrist_index = command.cfg.body_names.index(RIGHT_WRIST)
    if policy.stable_task:
        model = env.sim.mj_model
        policy.hand_limits = policy.hand_default.new_tensor(
            [model.joint(f"robot/{name}").range.tolist() for name in MOTORS]
        )
    if policy.correct_grasp:
        model = env.sim.mj_model
        upper = policy.hand_default.new_tensor(
            [model.joint(f"robot/{name}").range[1] for name in MOTORS[7:]]
        )
        policy.right_flexion_upper_action = (upper - policy.hand_default[7:]) / HAND_SCALE
    if policy.anchor is not None:
        bind_policy(policy.anchor, env, command)
        policy.anchor.protect_grasp(command)
        policy.set_anchor_phases(command)
    if policy.recovery_anchor is not None:
        bind_policy(policy.recovery_anchor, env, command)
    if policy.palm_alignment_anchor is not None:
        bind_policy(policy.palm_alignment_anchor, env, command)
        policy.alignment_arm = policy.hand_default.new_tensor(
            [name.startswith(("right_shoulder_", "right_elbow_", "right_wrist_")) for name in BODY]
        )
    if policy.use_reference_residual:
        action = env.action_manager.get_term("joint_pos")
        frames = torch.arange(command.library.num_frames, device=command.device)
        targets = command.library.ref(frames).joint_pos
        policy.reference_actions = (targets - action.offset[0, : len(BODY)]) / action.scale[
            0, : len(BODY)
        ]
