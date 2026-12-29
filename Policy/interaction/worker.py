"""Build one native SuperMimic training loop for all four G1/O6 tasks."""

import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from supermimic.policy.nets import Critic
from supermimic.training import loop

from Text2Video.artifacts import sha256, write_json

from .course import CONTINUATION, DECAY, FOUNDATION, resolve_inputs, stage_request, verified_parent
from .course_review import verify_config
from .environment import BODY, MOTORS, PaperStateIO
from .inputs import BASE, load
from .interaction_reward import InteractionReward
from .manipulation import Adapter, ButtonStateSpec, ManipulationActor, TaskState
from .numerics import guard
from .paper import EnvFactory, FullTaskConfig, FullTaskHeads, FullTaskTrainer, bind_policy
from .paper_dynamics import (
    STATE_FEATURES,
    PaperPolicy,
    PaperWorldModel,
    migrate_compact_weights,
)
from .pedal import pedal_geometry
from .plant import audit
from .reward_curriculum import STAGES


def configuration(task, job, data, parent):
    continuation = job.name == "continuation"
    if job.name not in ("foundation", "continuation") or continuation != (parent is not None):
        raise ValueError("Unexpected native training stage")
    plan = CONTINUATION if continuation else FOUNDATION
    cfg = FullTaskConfig()
    cfg.seed = 0
    cfg.data.npz_dir = data
    cfg.log_root = job
    cfg.run_name = "training"
    cfg.env.num_envs = plan.envs
    cfg.env.episode_length_s = plan.episode_seconds
    cfg.env.sampling_mode = "return"
    cfg.schedule.checkpoint_interval = plan.interval
    cfg.schedule.total_iterations = plan.stop
    cfg.schedule.restart_lr_on_resume = continuation
    cfg.schedule.lr_decay_fraction = 0.78125 if continuation else DECAY
    cfg.schedule.log_interval = 50
    cfg.schedule.warmup_iterations = 40
    cfg.schedule.updates_per_env_step = 0.4
    cfg.schedule.policy_updates_per_wm_update = 1
    cfg.wm_trainer.batch_size = cfg.policy_trainer.batch_size = plan.batch
    cfg.wm_trainer.window = 8
    cfg.wm_trainer.batches_per_update = 10
    cfg.policy_trainer.horizon = 32
    cfg.policy_trainer.gamma = 0.99
    cfg.policy_trainer.critic_epochs = 5
    cfg.policy_trainer.critic_minibatches = 4
    cfg.policy_trainer.lr = plan.policy_lr
    cfg.wm_trainer.lr = plan.world_lr
    cfg.grasp_safe = cfg.pedal_alignment = task == "pedal"
    cfg.response_course = continuation and task == "pedal"
    cfg.source_checkpoint = None if continuation else BASE
    cfg.resume = parent
    verify_config(asdict(cfg), continuation)
    return cfg


def make_trainer(task, cfg):
    if task == "pedal":
        adapter = EnvFactory(cfg.interaction_weight, False)
        geometry = pedal_geometry(cfg.data.npz_dir / "bin.xml")
        actor = partial(PaperPolicy, geometry=geometry, compact_objects=True)
    else:
        adapter = Adapter(cfg.data.npz_dir)
        actor = partial(ManipulationActor, task=task)
    if cfg.reward_profile == "contact-v2":
        from .contact_control import ContactManipulationActor, ContactPaperActor

        actor = (
            partial(ContactPaperActor, geometry=geometry, compact_objects=True)
            if task == "pedal"
            else partial(ContactManipulationActor, task=task)
        )
    with (
        patch.object(loop, "make_env", adapter),
        patch.object(loop, "AnalyticHeads", partial(FullTaskHeads, env_factory=adapter)),
        patch.object(loop, "WorldModel", PaperWorldModel),
        patch.object(loop, "Policy", actor),
        patch.object(
            loop, "Critic", lambda config, pcfg: Critic(config, feat_dim=STATE_FEATURES, pcfg=pcfg)
        ),
    ):
        return FullTaskTrainer(cfg)


def attach_task(task, trainer):
    cfg, cmd = trainer.cfg, trainer.command
    trainer.state_io = cmd.state_io = (PaperStateIO if task == "pedal" else TaskState)(trainer.env)
    trainer.policy.mask_actor = False
    trainer.wm.mask_dynamics = False
    bind_policy(trainer.policy, trainer.env, cmd)
    if task == "pedal":
        trainer.policy.protect_grasp(cmd)
    if task == "panel":
        trainer.wm.spec = ButtonStateSpec(cfg.world_model.state_spec, trainer.device)
    objective = InteractionReward(task, cmd)
    trainer.wm.objective = cmd.objective = objective
    trainer.wm.task_reward_body_indices = objective.pose_indices
    trainer.wm.task_reward_velocity_indices = getattr(objective, "velocity_indices", ())
    trainer.wm.interaction_weight = cfg.interaction_weight


def initialize(trainer, inputs):
    if trainer.cfg.resume is not None:
        if (
            trainer.iteration != FOUNDATION.stop
            or trainer.num_updates == 0
            or not all(
                opt.state
                for opt in (
                    trainer.wm_trainer.opt,
                    trainer.policy_trainer.opt,
                    trainer.policy_trainer.critic_opt,
                )
            )
        ):
            raise ValueError("Incomplete joint optimizer handoff")
        return
    saved = torch.load(BASE, map_location="cpu", weights_only=False)
    if (
        saved["iteration"] != 100000
        or sha256(BASE) != inputs["base_actor"]
        or trainer.iteration
        or trainer.num_updates
    ):
        raise ValueError("Expected fresh BONES-SEED 100K initialization")
    migrate_compact_weights(trainer, saved)
    write_json(
        trainer.log_dir / "initialization.json",
        {
            "source": str(BASE.resolve()),
            "iteration": saved["iteration"],
            "sha256": inputs["base_actor"],
            "compact_objects": True,
            "source_variant": "compatible_actor",
            "start_iteration": trainer.iteration,
            "start_updates": trainer.num_updates,
            "loaded_optimizer_state": False,
        },
    )
    trainer.save("initial.pt")


def track_updates(trainer):
    """Record the first actor update and consume only completed physical reviews."""
    update = trainer.policy_trainer.update
    feedback_path = trainer.log_dir / "reward_feedback.json"
    last_feedback = trainer.start_iteration
    warmup = {"start_updates": trainer.num_updates, "critic_only": False, "target_updates": 0}

    def after_dynamics(buffer):
        nonlocal last_feedback
        if (
            getattr(trainer.cfg, "adaptive_reward", trainer.cfg.response_course)
            and trainer.num_updates % 10 == 0
            and feedback_path.exists()
        ):
            report = load(feedback_path)
            if last_feedback < report["iteration"] <= trainer.iteration:
                weights = trainer.command.objective.weights
                weights.copy_(weights.new_tensor([report["weights"][name] for name in STAGES]))
                last_feedback = report["iteration"]
                print(
                    f"Reward feedback {last_feedback} at tick {trainer.iteration}: {weights.tolist()}",
                    flush=True,
                )
        metrics = update(buffer)
        if "first_actor_iteration" not in warmup:
            warmup.update(
                first_actor_iteration=trainer.iteration, first_actor_update_at=trainer.num_updates
            )
            write_json(trainer.log_dir / "warmup.json", warmup)
        return metrics

    trainer.policy_trainer.update = after_dynamics


def train(job):
    request = load(job / "request.json")
    task = request["task"]
    base, data, inputs = resolve_inputs(task)
    work = job.parent
    if work.parent != base or load(work / "inputs.json") != inputs or (job / "training").exists():
        raise ValueError("Unexpected run directory or changed training data")
    parent = verified_parent(work, task) if job.name == "continuation" else None
    if request != stage_request(task, job, data, inputs, parent):
        raise ValueError("Unexpected training request")
    cfg = configuration(task, job, data, parent)
    trainer = make_trainer(task, cfg)
    try:
        audit(trainer.env, trainer.log_dir / "plant.json")
        attach_task(task, trainer)
        initialize(trainer, inputs)
        guard(trainer)
        track_updates(trainer)
        print(
            f"{task}: {cfg.env.num_envs} environments, {len(BODY) + len(MOTORS)} motors, tick {trainer.iteration}",
            flush=True,
        )
        trainer.run()
    finally:
        trainer.env.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Use python -m yanling train DATASET")
    train(Path(sys.argv[1]).resolve(strict=True))
