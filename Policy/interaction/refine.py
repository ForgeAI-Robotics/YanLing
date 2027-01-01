"""Conservative joint refinement of a verified native task checkpoint."""

import fcntl
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from supermimic.envs.mdp.commands import MultiClipMotionCommand

from Text2Video.artifacts import sha256, write_json

from . import monitor, worker
from .course_review import counts, refinement_source
from .inputs import load
from .repeated_course import REPEATS, RepeatedCourse
from .reward_curriculum import STAGES

INTERVAL = 200
TICKS = 600


def apply_reset_course(cmd, course):
    """Mix starts and pre-contact cases with the original return-weighted resets."""
    # Use the native sampler directly, bypassing older task-specific reset mixtures.
    original = MultiClipMotionCommand._sample_frames.__get__(cmd)
    lib = cmd.library
    anchor = cmd.first_press if hasattr(cmd, "first_press") else cmd.onset
    draws = torch.zeros(3, device=cmd.device, dtype=torch.long)

    def sample(n):
        sampled = original(n)
        ids = lib.frame_clip[sampled]
        start = lib.clip_start[ids]
        near = torch.maximum(start, anchor[ids] - torch.randint(10, 51, (n,), device=cmd.device))
        u = torch.rand(n, device=cmd.device)
        # Advance from rehearsing approach to executing complete clips.
        group = (u >= (0.2 + 0.15 * course.level)).long() + (u >= 0.65).long()
        draws.index_add_(0, group, torch.ones_like(group))
        return torch.where(group == 0, start, torch.where(group == 1, near, sampled))

    cmd._sample_frames = sample
    return draws


class ContactReplay:
    """Keep a uniform sample and add contacts from recent batches."""

    def __init__(self, device, seed=123, batches=224):
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.capacity = batches
        self.count = 0
        self.next = 0

    def sample(self, x, y):
        data = torch.cat((x, y), dim=1)
        if self.count == 0:
            self.buffer = data.new_empty((self.capacity, *data.shape))
        self.buffer[self.next].copy_(data)
        self.next = (self.next + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)
        pool = self.buffer[: self.count].flatten(0, 1)
        contacts = pool[:, x.shape[1] : x.shape[1] + 4].any(-1).nonzero().flatten()

        def draw(size, n):
            return torch.randint(size, (n,), generator=self.rng, device=x.device)

        n = len(x) // 3 if len(contacts) else 0
        ids = draw(len(pool), len(x) - n)
        if n:
            ids = torch.cat((ids, contacts[draw(len(contacts), n)]))
        return pool[ids].split((x.shape[1], y.shape[1]), dim=1)


class ContactFit:
    """Fit imagination's contact estimates to measured simulation samples."""

    def __init__(self, policy, replay=None):
        self.replay = replay
        self.policy = policy
        self.opt = torch.optim.Adam(policy.contact_head.parameters(), lr=1e-3)
        self.reset()

    def reset(self):
        self.errors = []
        self.rows = 0

    def update(self):
        features, target = self.policy.sample
        if self.replay is not None:
            features, target = self.replay.sample(features, target)
        valid = torch.isfinite(features).all(-1) & torch.isfinite(target).all(-1)
        features, target = features[valid], target[valid]
        if not len(target):
            raise FloatingPointError("Empty sensor batch")
        model = self.policy.contact_head
        model.requires_grad_(True)
        try:
            logits = model(features)
            flags = F.binary_cross_entropy_with_logits(logits[:, :4], target[:, :4])
            force = F.mse_loss(logits[:, 4:8].sigmoid(), target[:, 4:8])
            slip = F.mse_loss(logits[:, 8:].tanh(), target[:, 8:])
            loss = flags + force + slip
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.errors.append(
                torch.stack(
                    [flags, force, slip, target[:, :4].mean(), target[:, 4:8].mean()]
                ).detach()
            )
            self.rows += len(target)
        finally:
            model.requires_grad_(False)

    def report(self):
        if not self.errors:
            return {}
        keys = ("flag_bce", "force_mse", "slip_mse", "active_fraction", "mean_scaled_force")
        data = torch.stack(self.errors)
        stats = {"rows": self.rows, "updates": len(self.errors)}
        for label, values in (("first", data[:10]), ("last", data[-10:])):
            stats[label] = dict(zip(keys, values.mean(0).tolist(), strict=True))
        self.reset()
        return stats


def initialize(trainer, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    trainer.wm.load_state_dict(saved["wm"])
    trainer.critic.load_state_dict(saved["critic"])
    missing, unexpected = trainer.policy.load_state_dict(saved["policy"], strict=False)
    if (
        unexpected
        or not missing
        or any(not k.startswith(("correction.", "contact_head.")) for k in missing)
    ):
        raise ValueError("Expected a plain native control checkpoint")
    if any(
        p.requires_grad != k.startswith("correction.") for k, p in trainer.policy.named_parameters()
    ):
        raise ValueError("Prior must remain frozen")
    trainer.command.objective.feedback_actor = trainer.policy
    trainer.command.bin_return.copy_(saved["bin_return"])
    trainer.command.bin_memory.copy_(saved["bin_memory"])
    return saved["iteration"]


def restore_correction(actor, opt, champion):
    weights = {
        k.removeprefix("correction."): v
        for k, v in champion["policy"].items()
        if k.startswith("correction.")
    }
    actor.correction.load_state_dict(weights)
    if hasattr(actor, "residual_bounds"):
        actor.residual_bounds.copy_(champion["policy"]["residual_bounds"])
    opt.load_state_dict(champion["policy_opt"])


def train(task, job, data, cfg, source):
    mode = "paper" if task == "pedal" else task
    course = RepeatedCourse(mode)
    trainer = worker.make_trainer(task, cfg)
    try:
        worker.audit(
            trainer.env, trainer.log_dir / "plant.json", source.parent / "training/plant.json"
        )
        worker.attach_task(task, trainer)
        step = initialize(trainer, source)
        actor = trainer.policy
        actor.enable_schedule()
        fit = ContactFit(actor, ContactReplay(trainer.device))
        draws = apply_reset_course(trainer.command, course)
        worker.guard(trainer)
        worker.track_updates(trainer)
        pt = trainer.policy_trainer
        opt = pt.opt
        old_update = pt.update
        set_lr = pt.set_lr

        history = []

        def adapt(lr):
            set_lr(lr)
            rate = course.actor_lr(trainer.iteration, TICKS, cfg.policy_trainer.lr)
            for group in opt.param_groups:
                group["lr"] = rate
            body, hand, cost = course.residual_settings(trainer.iteration, TICKS)
            actor.residual_bounds.copy_(actor.residual_bounds.new_tensor([body, hand]))
            trainer.command.objective.correction_cost = cost
            history.append([trainer.iteration, rate, body, hand, cost])

        def update(buffer):
            fit.update()
            return old_update(buffer)

        pt.update = update
        pt.set_lr = adapt
        save = trainer.save
        best = job / "best.pt"
        panel = {
            "task": task,
            "profile": cfg.reward_profile,
            "source_step": step,
            "source_sha256": sha256(source),
            "planned": TICKS,
            "selection": "repeated-development",
            "development_repeats": REPEATS,
            "reviews": [],
        }

        def review(name="ckpt_latest.pt"):
            # Save numbered candidates before the decision. Keep the accepted policy separate.
            if name == "ckpt_latest.pt":
                return
            if trainer.command.bin_return.requires_grad or trainer.command.bin_memory.requires_grad:
                raise RuntimeError("Gradients leaked into the reset sampler")
            save(name)
            tick = trainer.iteration
            path = trainer.log_dir / name
            dest = job / "evaluation" / str(tick)
            dest.mkdir(parents=True, exist_ok=True)
            monitor.link(path, dest / "candidate.pt")
            # Release unused allocator pages before opening fresh simulation processes.
            torch.cuda.empty_cache()

            def evaluate(index):
                target = dest / f"repeat-{index}"
                candidate = monitor.evaluate(mode, job, path, data, target)
                report = load(target / "evaluation.json")
                counts(task, report, candidate["sha256"], "validation")
                if candidate["iteration"] != tick:
                    raise ValueError("Unexpected checkpoint step")
                return candidate, report

            with ThreadPoolExecutor(
                max_workers=int(os.getenv("YANLING_REVIEW_WORKERS", "1"))
            ) as pool:
                trials = list(pool.map(evaluate, range(REPEATS)))
            digest = sha256(path)
            if any(candidate["sha256"] != digest for candidate, _ in trials):
                raise ValueError("Development checkpoint changed")
            decision = course.update([report for _, report in trials])
            row = {
                "iteration": tick,
                "sha256": digest,
                "score": [decision["complete"]],
                "repeats": decision["repeats"],
                "total": decision["total"],
            }
            if decision["promote"]:
                monitor.link(path, best)
                panel["best"] = row
            if decision["rollback"]:
                champion = torch.load(best, map_location="cpu", weights_only=False)
                # Only the deployed correction uses the RL optimizer. The estimator
                # learns from measured labels and never supplies the deployed actions.
                restore_correction(actor, opt, champion)
            weights = trainer.command.objective.weights
            weights.copy_(weights.new_tensor([decision["weights"][k] for k in STAGES]))
            info = {
                "candidate": row,
                "decision": decision,
                "schedule_columns": [
                    "tick",
                    "actor_lr",
                    "body_bound",
                    "hand_bound_rad",
                    "correction_cost",
                ],
                "schedule": history.copy(),
                "sensor": fit.report(),
                "reset_counts": draws.tolist(),
                "retained": panel["best"]["iteration"],
            }
            history.clear()
            draws.zero_()
            panel["reviews"].append(info)
            write_json(dest / "decision.json", info)
            write_json(job / "panel.json", panel)
            print("Development review", tick, decision, "retained", info["retained"], flush=True)

        trainer.save = review
        review("initial.pt")
        trainer.run()
        if (
            len(panel["reviews"]) != 1 + TICKS // INTERVAL
            or sha256(best) != panel["best"]["sha256"]
        ):
            raise ValueError("Missing or damaged refinement checkpoint")
        original = torch.load(source, map_location="cpu", weights_only=False)["policy"]
        if not all(torch.equal(v, actor.state_dict()[k].cpu()) for k, v in original.items()):
            raise ValueError("Frozen policy weights changed")
        write_json(
            job / "summary.json",
            {**panel, "frozen_prior_verified": True, "updates": trainer.num_updates},
        )
    finally:
        trainer.env.close()


def refine(task):
    base, data, inputs = worker.resolve_inputs(task)
    with (base / "course.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = base / load(base / "latest.json")["name"]
        if parent.resolve().parent != base.resolve() or inputs != load(parent / "inputs.json"):
            raise ValueError("Source provenance mismatch")
        selected, source = refinement_source(task, parent)
        prior = source.parent
        if selected["sha256"] != sha256(source) or load(prior / "request.json")["task"] != task:
            raise ValueError("Source provenance mismatch")
        raw = load(prior / "evaluation" / str(selected["iteration"]) / "evaluation.json")
        counts(task, raw, selected["sha256"], "validation")
        if raw["iteration"] != selected["iteration"]:
            raise ValueError("Source review does not match selected checkpoint")
        job = (
            base.parent
            / "repeated-refinement"
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            / "foundation"
        )
        job = job.resolve()
        job.mkdir(parents=True)
        cfg = worker.configuration(task, job, data, None)
        cfg.reward_profile = "contact-v2"
        cfg.source_checkpoint = source
        cfg.schedule.total_iterations = TICKS
        cfg.schedule.checkpoint_interval = INTERVAL
        cfg.schedule.lr_decay_fraction = 1.0
        cfg.wm_trainer.lr = 2e-5
        req = worker.stage_request(task, job, data, inputs, None)
        req.update(
            phase="refinement",
            reward_profile=cfg.reward_profile,
            source=str(source),
            source_review=selected,
            train=[sys.executable, *sys.orig_argv[1:]],
            monitor="synchronous development",
            body_control="bounded_residual",
            hand_control="bounded_contact_residual",
            plan={
                "schedule": asdict(cfg.schedule),
                "actor_lr": cfg.policy_trainer.lr,
                "world_lr": cfg.wm_trainer.lr,
            },
            selection="repeated-development",
            development_repeats=REPEATS,
            actor_schedule="local_cosine_floor_0.25",
            residual_schedule="bounded_linear",
            sensor_training={
                "replay_batches": 224,
                "contact_fraction": 1 / 3,
                "seed": 123,
                "keep_estimator_on_rollback": True,
            },
            gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        req["observations"].extend(
            [
                "relative_wrist",
                "reference_object_delta_10",
                "contact_groups",
                "normal_force",
                "relative_velocity",
            ]
        )
        write_json(job / "request.json", req)
        print("Refinement", job, flush=True)
        train(task, job, data, cfg, source)
        return job
