"""Matched task policy comparisons. PPO uses observed simulation rewards."""

import time
from dataclasses import asdict

import torch
from supermimic.training.schedule import cosine_lr
from torch import nn

from Policy.native.ppo import advantages


def actor_input(x, blind):
    return torch.zeros_like(x) if blind else x


def run(trainer):
    if trainer.cfg.algorithm == "world":
        return trainer.run()
    if trainer.cfg.algorithm != "ppo" or trainer.cfg.resume or trainer.world != 1:
        raise ValueError("PPO requires a fresh single-device run")
    if trainer.cfg.mask_dynamics:
        raise ValueError("PPO has no dynamics model to mask")
    return on_policy(trainer)


def on_policy(t):
    cfg, env, actor = t.cfg, t.env, t.policy
    paper = hasattr(t, "state_io")
    io = t.state_io if paper else t.bin_state
    if paper and (actor.uses_palm_proxy or actor.anchor or actor.pedal_baseline):
        raise ValueError("Use the compact actor without additional controllers")
    obs, _ = env.reset()
    sh = cfg.schedule
    n = env.num_envs
    state = io.read()
    critic = nn.Sequential(
        nn.Linear(state.size(-1) + obs["goal"].size(-1), 256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, 1),
    ).to(state.device)
    ao = torch.optim.Adam(actor.parameters(), lr=cfg.policy_trainer.lr, betas=(0.9, 0.95))
    co = torch.optim.Adam(critic.parameters(), lr=cfg.policy_trainer.critic_lr)
    sigma = 0.10
    start = time.monotonic()

    def mean(h, g, s, f):
        return actor.act_for_frame(h, g, s, f) if paper else actor.act_from_state(h, g, s)

    while t.iteration < sh.total_iterations:
        horizon = min(
            25,
            sh.total_iterations - t.iteration,
            sh.checkpoint_interval - t.iteration % sh.checkpoint_interval,
        )
        samples = []
        with torch.no_grad():
            for _ in range(horizon):
                h, g, s, f = (
                    obs["policy"].clone(),
                    obs["goal"].clone(),
                    io.read().clone(),
                    t.command.frame.clone(),
                )
                mu = mean(h, g, s, f)
                noise = torch.randn_like(mu)
                mask = torch.ones_like(mu)
                if paper:
                    mask[:, 29:35] = 0
                    mask[:, 35:] = (actor.release_ramp[f, None] > 0).float()
                action = mu + sigma * noise * mask
                prob = -0.5 * (noise * mask).square().sum(-1)
                obs, reward, term, timeout, _ = env.step(action.clone())
                samples.append((h, g, s, f, action, prob, mask, mu, reward.clone(), term | timeout))
                t.iteration += 1
            h, g, s, f, a, old, mask, means, r, done = [
                torch.stack(x) for x in zip(*samples, strict=True)
            ]
            v = critic(torch.cat((s, g), -1)).squeeze(-1)
            last = critic(torch.cat((io.read(), obs["goal"]), -1)).flatten()
            adv = advantages(
                r, done, v, last, cfg.policy_trainer.gamma, cfg.policy_trainer.gae_lambda
            )
            returns = (adv + v).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
            h, g, s, f, a, old, mask, means = [
                x.flatten(0, 1) for x in (h, g, s, f, a, old, mask, means)
            ]
        lr = cosine_lr(
            t.iteration,
            sh.total_iterations,
            cfg.policy_trainer.lr,
            sh.lr_final_ratio,
            sh.lr_decay_fraction,
        )
        ao.param_groups[0]["lr"] = lr
        stop_actor = False
        max_kl = 0.0
        for _ in range(4):
            for j in torch.randperm(n * horizon, device=s.device).split(4096):
                loss = 0.0
                if not stop_actor:
                    new_mean = mean(h[j], g[j], s[j], f[j])
                    kl = float(
                        (
                            ((new_mean.detach() - means[j]) * mask[j] / sigma).square().sum(-1)
                            * 0.5
                        ).mean()
                    )
                    max_kl = max(max_kl, kl)
                    stop_actor = kl > 0.02
                    if not stop_actor:
                        e = (a[j] - new_mean) * mask[j] / sigma
                        log_ratio = -0.5 * e.square().sum(-1) - old[j]
                        ratio = log_ratio.clamp(-20, 20).exp()
                        loss = -torch.minimum(adv[j] * ratio, adv[j] * ratio.clamp(0.8, 1.2)).mean()
                value = critic(torch.cat((s[j], g[j]), -1)).flatten()
                vf = nn.functional.mse_loss(value, returns[j])
                ao.zero_grad(set_to_none=True)
                co.zero_grad(set_to_none=True)
                (loss + vf).backward()
                for net in (actor, critic):
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                if not stop_actor:
                    ao.step()
                    t.num_updates += 1
                co.step()
        if t.iteration % sh.log_interval == 0 or t.iteration == sh.total_iterations:
            print(
                "PPO",
                t.iteration,
                "updates",
                t.num_updates,
                "KL_max",
                round(max_kl, 5),
                "reward",
                float(r.mean()),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if t.iteration % sh.checkpoint_interval == 0 or t.iteration == sh.total_iterations:
            path = t.log_dir / f"ckpt_{t.iteration:07d}.pt"
            # The evaluator only uses the initial dynamics for a separate forecasting diagnostic.
            torch.save(
                {
                    "config": asdict(cfg),
                    "iteration": t.iteration,
                    "num_updates": t.num_updates,
                    "policy": actor.state_dict(),
                    "wm": t.wm.state_dict(),
                    "ppo_value": critic.state_dict(),
                    "algorithm": "ppo",
                },
                path.with_suffix(".pending"),
            )
            path.with_suffix(".pending").replace(path)
            for old_path in sorted(t.log_dir.glob("ckpt_[0-9]*.pt"))[:-2]:
                old_path.unlink()
    env.close()
