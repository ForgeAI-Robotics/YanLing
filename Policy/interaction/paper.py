"""Train a SuperMimic world model and policy on the complete pedal-and-drop task."""

import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import torch
import tyro
from supermimic.config import TrainConfig
from supermimic.policy.nets import Critic
from supermimic.training import loop

from . import comparison
from .bin_dynamics import PedalTrainer
from .environment import BODY, HAND_SCALE, MOTORS, PaperStateIO, build_env
from .paper_dynamics import (
    STATE_FEATURES,
    InteractionObjective,
    PaperPolicy,
    PaperWorldModel,
    UprightTaskObjective,
    migrate_compact_weights,
    migrate_weights,
)
from .pedal import pedal_geometry
from .plant import audit as audit_plant
from .reference_tracking import (
    RIGHT_WRIST,
    MotionTrackingObjective,
    palm_offset_in_wrist,
    simulation_wrist,
)
from .reward_curriculum import STAGES
from .warmup import ActorWarmup


@dataclass
class FullTaskConfig(TrainConfig):
    algorithm: Literal["world", "ppo"] = "world"
    response_course: bool = False
    mask_actor: bool = False
    mask_dynamics: bool = False
    source_checkpoint: Path | None = None
    compact_objects: bool = False
    world_model_checkpoint: Path | None = None
    anchor_checkpoint: Path | None = None
    correct_grasp: bool = False
    reference_residual: bool = False
    adaptive_reward: bool = False
    interaction_weight: float = 1.0
    policy_delay_updates: int = 200
    policy_warmup_mode: Literal["since_reward_reset", "legacy_absolute"] = "since_reward_reset"
    grasp_safe: bool = False
    reset_reward_state: bool = False
    pedal_alignment: bool = False
    ego_camera: Path | None = None
    ego_visible_reward: float = 0.25
    ego_hidden_penalty: float = 0.35
    reference_tracking: bool = False
    body_perturbations: bool = False
    stable_task: bool = False
    support_slip_weight: float = 0.0
    independent_pedal_reward: bool = False
    pedal_priority: bool = False
    balance_recovery: bool = False
    palm_alignment: bool = False
    palm_alignment_limit: float = 0.35
    tracking_body_residual: float = 0.65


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


def main():
    cfg = tyro.cli(FullTaskConfig)
    if (
        sum(
            checkpoint is not None
            for checkpoint in (cfg.resume, cfg.source_checkpoint, cfg.world_model_checkpoint)
        )
        != 1
    ):
        raise ValueError(
            "Provide one exact resume, source checkpoint, or world-model-only checkpoint"
        )
    if cfg.correct_grasp and (cfg.anchor_checkpoint is None or not cfg.grasp_safe):
        raise ValueError("Grasp correction requires a frozen anchor and grasp protection")
    if cfg.compact_objects and (cfg.anchor_checkpoint or cfg.world_model_checkpoint):
        raise ValueError("Compact training requires a compatible source or exact resume")
    if cfg.ego_camera is not None and not (
        0 < cfg.ego_visible_reward < float("inf") and 0 < cfg.ego_hidden_penalty < float("inf")
    ):
        raise ValueError("Ego reward and penalty must both be finite and positive")
    if cfg.reference_tracking and (
        not cfg.compact_objects
        or cfg.ego_camera
        or cfg.adaptive_reward
        or cfg.reference_residual
        or cfg.grasp_safe
        or not 0 < cfg.tracking_body_residual <= 1
    ):
        raise ValueError(
            "Tracking requires a compact pedal initializer and a bounded body residual"
        )
    if cfg.body_perturbations and not cfg.reference_tracking:
        raise ValueError("Body-only perturbations are configured for reference tracking")
    if cfg.stable_task and not (cfg.reference_tracking and cfg.body_perturbations):
        raise ValueError(
            "Stable task training requires tracking initialization and body perturbations"
        )
    if not 0 <= cfg.support_slip_weight < float("inf") or (
        cfg.support_slip_weight and not cfg.stable_task
    ):
        raise ValueError(
            "Support slip requires the stable task profile and a finite nonnegative weight"
        )
    if cfg.independent_pedal_reward and not cfg.stable_task:
        raise ValueError("Independent pedal rewards require the stable task profile")
    if cfg.pedal_priority and not cfg.independent_pedal_reward:
        raise ValueError("Pedal priority requires the independent pedal reward")
    if cfg.balance_recovery and (not cfg.independent_pedal_reward or cfg.pedal_priority):
        raise ValueError(
            "Balance recovery uses the independent opening reward without pedal priority"
        )
    if cfg.palm_alignment and (
        not cfg.independent_pedal_reward or cfg.balance_recovery or cfg.pedal_priority
    ):
        raise ValueError("Palm alignment uses the independent opening reward as a separate stage")
    if cfg.palm_alignment and not 0 < cfg.palm_alignment_limit <= 1.0:
        raise ValueError("Palm alignment residual limit must be in (0, 1]")
    create_env = EnvFactory(
        cfg.interaction_weight,
        cfg.body_perturbations,
        cfg.stable_task,
        cfg.pedal_priority,
        cfg.palm_alignment,
    )
    geometry = pedal_geometry(cfg.data.npz_dir / "bin.xml")

    def create_actor(policy_config):
        policy = PaperPolicy(policy_config, geometry, compact_objects=cfg.compact_objects)
        policy.correct_grasp = cfg.correct_grasp
        policy.stable_task = cfg.stable_task
        if cfg.palm_alignment:
            policy.add_palm_alignment_anchor(
                policy_config,
                geometry,
                cfg.tracking_body_residual,
                alignment_limit=cfg.palm_alignment_limit,
            )
        elif cfg.balance_recovery:
            policy.add_recovery_anchor(policy_config, geometry, cfg.tracking_body_residual)
        elif cfg.reference_tracking:
            policy.add_pedal_baseline(policy_config, geometry, cfg.tracking_body_residual)
        if cfg.anchor_checkpoint is not None:
            policy.add_frozen_anchor(policy_config, geometry)
        return policy

    with (
        patch.object(loop, "make_env", create_env),
        patch.object(loop, "AnalyticHeads", partial(FullTaskHeads, env_factory=create_env)),
        patch.object(loop, "WorldModel", PaperWorldModel),
        patch.object(loop, "Policy", create_actor),
        patch.object(
            loop, "Critic", lambda config, pcfg: Critic(config, feat_dim=STATE_FEATURES, pcfg=pcfg)
        ),
    ):
        trainer = FullTaskTrainer(cfg)
    trainer.policy.mask_actor = cfg.mask_actor
    trainer.wm.mask_dynamics = cfg.mask_dynamics
    audit_plant(trainer.env, trainer.log_dir / "plant.json")
    trainer.state_io = PaperStateIO(trainer.env)
    trainer.command.state_io = trainer.state_io
    trainer.policy.use_reference_residual = cfg.reference_residual
    bind_policy(trainer.policy, trainer.env, trainer.command)
    if cfg.pedal_alignment and not cfg.grasp_safe:
        raise ValueError("Pedal alignment continuation requires grasp protection")
    if cfg.adaptive_reward and not (cfg.grasp_safe and cfg.pedal_alignment):
        raise ValueError("Staged rewards require wrist and pedal geometry")
    if cfg.stable_task:
        objective = UprightTaskObjective(
            trainer.command,
            cfg.support_slip_weight,
            independent_pedal_reward=cfg.independent_pedal_reward,
            pedal_priority=cfg.pedal_priority,
            balance_recovery=cfg.balance_recovery,
            palm_alignment=cfg.palm_alignment,
        )
        # Actor observation is passed the first wrist pose by the imagination loop.
        assert objective.pose_indices[0] == trainer.policy.imagined_wrist_index
    elif cfg.reference_tracking:
        objective = MotionTrackingObjective(trainer.command)
    else:
        objective = InteractionObjective(
            trainer.command,
            grasp_safe=cfg.grasp_safe,
            pedal_alignment=cfg.pedal_alignment,
            staged_reward=cfg.adaptive_reward,
            ego_camera=cfg.ego_camera,
            ego_visible_reward=cfg.ego_visible_reward,
            ego_hidden_penalty=cfg.ego_hidden_penalty,
        )
    if cfg.response_course:
        if not (
            cfg.adaptive_reward
            and cfg.pedal_alignment
            and cfg.grasp_safe
            and cfg.algorithm == "world"
        ):
            raise ValueError("The response course requires staged paper training")
        objective.independent_pedal_reward = True
        objective.course_palm_offset = trainer.command.paper.new_tensor(
            palm_offset_in_wrist(trainer.env.sim.mj_model)
        )
        objective.weights.copy_(objective.weights.new_tensor([1.0, 1.4, 0.6, 1.2]))
    if cfg.world_model_checkpoint is not None:
        source = cfg.world_model_checkpoint.resolve(strict=True)
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        trainer.wm.load_state_dict(checkpoint["wm"])
        if trainer.policy.anchor is not None:
            anchor = torch.load(cfg.anchor_checkpoint, map_location="cpu", weights_only=False)
            trainer.policy.anchor.load_state_dict(anchor["policy"])
            del anchor
        if cfg.reference_residual or trainer.policy.anchor is not None:
            with torch.no_grad():
                layer = trainer.policy.decoder.mlp.net[-1]
                layer.weight.zero_()
                layer.bias.zero_()
        if trainer.is_main:
            (trainer.log_dir / "initialization.json").write_text(
                json.dumps(
                    {
                        "world_model": str(source),
                        "source_iteration": checkpoint["iteration"],
                        "actor": "new_policy_with_zero_initial_residual"
                        if cfg.reference_residual or trainer.policy.anchor is not None
                        else "randomly_initialized",
                        "frozen_anchor": str(cfg.anchor_checkpoint)
                        if cfg.anchor_checkpoint
                        else None,
                        "critic": "randomly_initialized",
                        "loaded_optimizer_state": False,
                    },
                    indent=2,
                )
                + "\n"
            )
        del checkpoint
    if cfg.grasp_safe:
        trainer.policy.protect_grasp(trainer.command)
    trainer.wm.task_reward_body_indices = objective.pose_indices
    trainer.wm.task_reward_velocity_indices = getattr(objective, "velocity_indices", ())
    if cfg.reset_reward_state:
        if cfg.resume is None or not cfg.grasp_safe:
            raise ValueError(
                "Resetting reward state requires a checkpoint and the updated grasp reward"
            )
        trainer.critic.load_state_dict(
            Critic(cfg.critic, feat_dim=STATE_FEATURES, pcfg=cfg.policy).state_dict()
        )
        if not cfg.pedal_alignment:
            with torch.no_grad():
                output = trainer.policy.decoder.mlp.net[-1]
                output.weight[-6:].zero_()
                output.bias[-6:].zero_()
        trainer.policy_trainer.opt.state.clear()
        trainer.policy_trainer.critic_opt.state.clear()
        trainer.command.bin_return.fill_(trainer.command.cfg.g_max)
        trainer.command.bin_memory.fill_(1.0 / trainer.command.library.num_bins)
        print(
            "[INFO] Reinitialized the critic and sampling statistics for the new reward.",
            flush=True,
        )
    trainer.command.objective = objective
    trainer.wm.objective = objective
    trainer.wm.interaction_weight = cfg.interaction_weight
    if cfg.source_checkpoint is not None:
        source = cfg.source_checkpoint.resolve(strict=True)
        source_variant = "legacy_pedal"
        if cfg.balance_recovery or cfg.palm_alignment:
            saved = torch.load(source, map_location="cpu", weights_only=False)
            profile = "balance_recovery" if cfg.palm_alignment else "pedal_priority"
            prefix = "palm_alignment_anchor" if cfg.palm_alignment else "recovery_anchor"
            if not saved["config"].get(profile) or not saved["config"].get("compact_objects"):
                raise ValueError(f"Expected a compact {profile} checkpoint")
            getattr(trainer.policy, prefix).load_state_dict(saved["policy"])
            own = {
                k: v
                for k, v in saved["policy"].items()
                if not k.startswith(("pedal_baseline.", "recovery_anchor."))
            }
            missing, unexpected = trainer.policy.load_state_dict(own, strict=False)
            if unexpected or any(not name.startswith(prefix + ".") for name in missing):
                raise ValueError(f"{prefix} is incompatible with the source checkpoint")
            layer = trainer.policy.decoder.mlp.net[-1]
            with torch.no_grad():
                layer.weight.zero_()
                layer.bias.zero_()
            trainer.wm.load_state_dict(saved["wm"])
            iteration = saved["iteration"]
            source_variant = f"frozen_{profile}_actor_with_zero_residual"
            del saved
        elif cfg.compact_objects:
            saved = torch.load(source, map_location="cpu", weights_only=False)
            source_variant = (
                "compact_pedal"
                if saved["config"].get("bin_actor_observation_dim") == 10
                else "compatible_actor"
            )
            if cfg.reference_tracking and source_variant != "compact_pedal":
                raise ValueError("Tracking expects the compact pedal checkpoint")
            migrate_compact_weights(trainer, saved)
            iteration = saved["iteration"]
            del saved
        else:
            iteration = migrate_weights(trainer, source)
        if trainer.is_main:
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            (trainer.log_dir / "initialization.json").write_text(
                json.dumps(
                    {
                        "source": str(source),
                        "iteration": iteration,
                        "sha256": digest,
                        "compact_objects": cfg.compact_objects,
                        "source_variant": source_variant,
                        "start_iteration": trainer.iteration,
                        "start_updates": trainer.num_updates,
                        "loaded_optimizer_state": False,
                        "ego_camera": str(cfg.ego_camera) if cfg.ego_camera else None,
                        "ego_visible_reward": cfg.ego_visible_reward,
                        "ego_hidden_penalty": cfg.ego_hidden_penalty,
                    },
                    indent=2,
                )
                + "\n"
            )
        trainer.save("initial.pt")
        print(
            f"Initialized from source iteration {iteration}; {trainer.command.library.num_clips} full clips.",
            flush=True,
        )

    update_policy = trainer.policy_trainer.update
    cold_actor_run = (
        (cfg.reference_tracking and cfg.resume is None)
        or cfg.world_model_checkpoint is not None
        or (
            cfg.resume is not None
            and cfg.adaptive_reward
            and (cfg.reference_residual or cfg.anchor_checkpoint)
            and not cfg.reset_reward_state
        )
    )
    warmup = ActorWarmup(
        0 if cold_actor_run else trainer.num_updates,
        cfg.policy_delay_updates,
        cfg.reset_reward_state or cold_actor_run,
        cfg.policy_warmup_mode == "legacy_absolute",
    )
    if trainer.is_main:
        initial_weights = _actor_fingerprint(trainer.policy) if warmup.critic_only else None
        audit = {
            "mode": cfg.policy_warmup_mode,
            "start_updates": trainer.num_updates,
            "target_updates": warmup.target,
            "critic_only": warmup.critic_only,
            "initial_actor_sha256": initial_weights,
        }
        (trainer.log_dir / "warmup.json").write_text(json.dumps(audit, indent=2) + "\n")

    last_feedback = -1
    feedback_path = trainer.log_dir / "reward_feedback.json"

    def update_after_dynamics(buffer):
        nonlocal last_feedback
        if cfg.adaptive_reward and trainer.num_updates % 10 == 0 and feedback_path.exists():
            feedback = json.loads(feedback_path.read_text())
            if feedback["iteration"] > last_feedback:
                values = [feedback["weights"][stage] for stage in STAGES]
                objective.weights.copy_(objective.weights.new_tensor(values))
                last_feedback = feedback["iteration"]
                if trainer.is_main:
                    print(
                        f"[reward] at {trainer.iteration}, evaluation {last_feedback}: {values}",
                        flush=True,
                    )
        if trainer.num_updates < warmup.target:
            return update_policy(buffer, update_actor=False) if warmup.critic_only else {}
        if trainer.is_main and "first_actor_update_at" not in audit:
            audit["first_actor_update_at"] = trainer.num_updates
            audit["first_actor_iteration"] = trainer.iteration
            if initial_weights is not None:
                audit["actor_unchanged_during_warmup"] = (
                    _actor_fingerprint(trainer.policy) == initial_weights
                )
                if not audit["actor_unchanged_during_warmup"]:
                    raise RuntimeError("Actor changed during critic-only warm-up")
            (trainer.log_dir / "warmup.json").write_text(json.dumps(audit, indent=2) + "\n")
        return update_policy(buffer)

    trainer.policy_trainer.update = update_after_dynamics

    delay = max(0, warmup.target - trainer.num_updates)
    print(
        f"Physical actions = 29 body + 12 O6; world state = 139; "
        f"imagination horizon = {cfg.policy_trainer.horizon}; "
        f"policy delay after replay warm-up = {delay} additional dynamics updates.",
        flush=True,
    )
    comparison.run(trainer)


def _actor_fingerprint(policy):
    digest = hashlib.sha256()
    for value in policy.state_dict().values():
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


if __name__ == "__main__":
    main()
