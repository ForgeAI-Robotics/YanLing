"""On-policy clipped surrogate control of the same bounded motor residual."""

import json

import torch
from torch.nn import functional as F


def advantages(reward, done, value, bootstrap, gamma=0.99, lam=0.95):
    result = torch.empty_like(value)
    prev = torch.zeros_like(bootstrap)
    for t in range(len(value) - 1, -1, -1):
        prev = reward[t] - value[t] + gamma * (~done[t]) * (bootstrap + lam * prev)
        result[t] = prev
        bootstrap = value[t]
    return result


class Rollout:
    sigma = 0.12

    def __init__(self):
        self.samples = []

    def __call__(self, features, mean):
        noise = torch.randn_like(mean)
        action = mean + self.sigma * noise
        self.sample = features, action, -0.5 * noise.square().sum(-1)
        return action

    def record(self, loop, x, y, u, pre, done):
        bank, t = loop.bank, loop.t
        fault = loop.sim.fault
        label = 2 * loop.layout + fault.long()
        ref = bank.u[label, t]
        critic = torch.cat((x, ref), 1)
        target = torch.cat((pre, u[:, 29:]), 1)
        obs = torch.cat((loop.student.sense(x, loop.prev), target), 1)
        drift = (loop.actor(obs) - loop.anchor(obs)).square().mean(1)
        reward = loop.step_reward(y, u, loop.prev, ref, label, t + 1, fault, drift)
        self.samples.append((*self.sample, critic, reward, done.clone()))

    def update(self, loop):
        from .joint import learn

        obs, actions, old, critic, reward, done = [
            torch.stack(x) for x in zip(*self.samples, strict=True)
        ]
        with torch.no_grad():
            labels = 2 * loop.layout + loop.sim.fault.long()
            next_input = torch.cat((loop.sim.read(), loop.bank.u[labels, loop.t]), 1)
            value = loop.value(critic).squeeze(-1)
            adv = advantages(reward, done, value, loop.value(next_input).flatten())
            target = (adv + value).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
        obs, actions, old, critic = [a.flatten(0, 1) for a in (obs, actions, old, critic)]
        for _ in range(4):
            for j in torch.randperm(len(old), device=old.device).chunk(4):
                z = (actions[j] - loop.actor(obs[j])) / self.sigma
                ratio = (-0.5 * z.square().sum(-1) - old[j]).exp()
                loss = -torch.minimum(ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]).mean()
                learn(loss, loop.aopt, 1.0)
                learn(F.mse_loss(loop.value(critic[j]).flatten(), target[j]), loop.vopt, 1.0)
        print(
            "PPO", loop.it, "reward", float(reward.mean()), "loss", float(loss.detach()), flush=True
        )


def optimize(loop):
    ticks = loop.args.prefill_ticks + loop.args.steps
    if ticks != {"pedal": 666, "jug": 791}[loop.args.task]:
        raise ValueError("Expected a calibrated fixed budget")
    loop.spec.update(
        algorithm="ppo", rollout=37, epochs=4, minibatches=4, sigma=Rollout.sigma, clip=0.2
    )
    (loop.out / "config.json").write_text(json.dumps(loop.spec, indent=2))
    batches = (ticks + 36) // 37
    for _ in range(batches):
        rollout = Rollout()
        for _ in range(min(37, ticks - loop.it)):
            loop.collect(rollout)
            # Hold disturbance progression to the same collection clock as world training.
            loop.updates = max(0, (loop.it - loop.args.prefill_ticks - 39) * 2 // 5)
        rollout.update(loop)
    torch.save(
        {
            "actor": loop.actor.state_dict(),
            "critic": loop.value.state_dict(),
            "updates": batches * 4 * 4,
            "iteration": loop.it,
        },
        loop.out / "latest.pt",
    )
    return batches * 4 * 4
