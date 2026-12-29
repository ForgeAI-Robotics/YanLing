"""Reject nonfinite gradients before Adam mutates either weights or moments."""

from functools import wraps

import torch


class InvalidRollout(FloatingPointError):
    """Do not form more targets from an invalid imagined trajectory."""


def protect(optimizer, name, *, reject_rollout=False):
    original = optimizer.step
    skipped = 0

    @wraps(original)
    def step(*args, **kwargs):
        nonlocal skipped
        grads = [
            p.grad
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if grads and not torch.isfinite(torch.stack(torch._foreach_norm(grads))).all():
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"Skipped nonfinite {name} gradient, count {skipped}", flush=True)
            if reject_rollout:
                raise InvalidRollout(name)
            if skipped >= 8:
                raise FloatingPointError(f"Repeated invalid {name} gradients")
            return None
        return original(*args, **kwargs)

    optimizer.step = step


def guard(trainer):
    if hasattr(trainer, "buffer"):
        guard_replay(trainer.buffer)
    protect(trainer.wm_trainer.opt, "world")
    policy = trainer.policy_trainer
    protect(policy.opt, "actor", reject_rollout=True)
    protect(policy.critic_opt, "critic", reject_rollout=True)
    update = policy.update
    failures = 0

    @wraps(update)
    def checked(*args, **kwargs):
        nonlocal failures
        try:
            metrics = update(*args, **kwargs)
        except InvalidRollout as exc:
            # SuperMimic freezes the model and critic during the actor step.
            # A failed backward pass must not strand either network in that mode.
            policy.wm.requires_grad_(True)
            policy.critic.requires_grad_(True)
            policy.opt.zero_grad(set_to_none=True)
            policy.critic_opt.zero_grad(set_to_none=True)
            failures += 1
            print(f"Discarded invalid {exc} rollout at tick {trainer.iteration}", flush=True)
            if failures >= 8:
                raise FloatingPointError("Eight invalid policy rollouts") from exc
            return {"invalid_rollout": 1.0, "actor_updated": float(str(exc) == "critic")}
        return metrics

    policy.update = checked


def verify_weights(modules):
    for module in modules:
        norms = torch._foreach_norm([p.detach() for p in module.parameters()])
        if not torch.isfinite(torch.stack(norms)).all():
            raise FloatingPointError(f"Invalid weights in {type(module).__name__}")


def guard_replay(buffer):
    """Keep corrupt transitions out of sampled windows and cut history across each gap."""
    add = buffer.add
    skipped = 0

    @torch.no_grad()
    @wraps(add)
    def checked(env_ids, s, a, a_exec, xi, r, *args, **kwargs):
        nonlocal skipped
        slot = buffer.ptr[env_ids]
        add(env_ids, s, a, a_exec, xi, r, *args, **kwargs)
        finite = torch.isfinite(torch.cat((s, a, a_exec, xi, r[:, None]), -1)).all(-1)
        if not finite.all():
            bad = env_ids[~finite]
            buffer.valid[bad, slot[~finite]] = False
            buffer.end_episode(bad)
            skipped += len(bad)
            print(f"Nonfinite replay rows excluded: {len(bad)} (total {skipped})", flush=True)

    buffer.add = checked
