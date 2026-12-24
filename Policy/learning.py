"""Short-horizon differentiable dynamics and bounded G1/O6 residual control."""

from contextlib import contextmanager

import torch
from torch import nn


def network(inputs, outputs, hidden=(256, 128)):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.SiLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class Residual(nn.Module):
    def __init__(self, width, hidden=(256, 128)):
        super().__init__()
        self.net = network(width * 2 + 41, 41, hidden)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("limit", torch.tensor([0.32] * 29 + [0.15] * 12))

    def forward(self, state, goal, nominal):
        return self.limit * self.net(torch.cat((state, goal, nominal), -1)).tanh()


@contextmanager
def fixed(model):
    model.requires_grad_(False)
    try:
        yield
    finally:
        model.requires_grad_(True)


class Learner:
    """Fit simulator increments, then update only the residual through imagined states."""

    def __init__(self, width, limits, device, *, actor_lr=3e-5, model_lr=3e-4):
        self.device = device
        self.actor = Residual(width).to(device)
        self.dynamics = network(width + 41, width).to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.model_opt = torch.optim.Adam(self.dynamics.parameters(), lr=model_lr)
        self.bounds = torch.as_tensor(limits, device=device, dtype=torch.float32).T

    @staticmethod
    def step(loss, module, opt):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    def update(self, episode, horizon, batch=64, *, warmup=False, emphasize_start=False):
        state, action, nominal, goal = [
            torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in episode
        ]
        if not 1 <= horizon <= len(action):
            raise ValueError("Episode too short for imagination horizon")

        def windows(count):
            indices = torch.randint(count, (batch,), device=self.device)
            if emphasize_start:
                # Keep full-episode coverage and include the handoff in both optimizers.
                n = max(1, batch // 4)
                indices[:n] = torch.randint(min(50, count), (n,), device=self.device)
                indices[0] = 0
            return indices

        i = windows(len(action))
        delta = self.dynamics(torch.cat((state[i], action[i]), -1))
        model_loss = (state[i] + delta - state[i + 1]).square().mean()
        self.step(model_loss, self.dynamics, self.model_opt)
        if warmup:
            return {"dynamics_mse": model_loss.item()}
        i = windows(len(action) - horizon + 1)
        x = state[i]
        loss = 0.0
        with fixed(self.dynamics):
            for k in range(horizon):
                j = i + k
                correction = self.actor(x, goal[j], nominal[j])
                u = torch.clamp(nominal[j] + correction, *self.bounds)
                x = x + self.dynamics(torch.cat((x, u), -1))
                error = (x - goal[j]).square()
                loss = loss + 0.97**k * (
                    error[:, :89].mean() + error[:, 89:].mean() + 0.1 * correction.square().mean()
                )
            self.step(loss, self.actor, self.actor_opt)
        return {"dynamics_mse": model_loss.item(), "imagined_cost": loss.item()}
