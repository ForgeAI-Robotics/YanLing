"""Recovery-only posture blending in a ten-tick BONES goal preview.

Options encode strength, onset tick, duration, upright weight and initial-pose
weight. The two posture rows are the fitted terminal and initial body intents.
The policy memory carries its own miss probability and internal tick counter.
"""

import torch


def check_recovery_horizon(task, states, commands):
    """The initial state precedes the 542 motor transitions, including the tail."""
    if task != "jug" or commands != 542 or states != commands + 1:
        raise ValueError("Jug recovery requires 542 motor commands and 543 states")


def transition(features, t, start, duration, standing, strength):
    """Smoothly restore joint posture and gravity and include the product-rule velocity."""
    x = ((t - start) / duration).clamp(0, 1)
    a = x.square() * (3 - 2 * x) * strength
    rate = 300 * x * (1 - x) / duration * strength
    target = torch.lerp(features, standing, a)
    gravity = torch.nn.functional.normalize(target[..., 58:61], dim=-1)
    dq = target[..., 29:58] + rate * (standing[..., :29] - features[..., :29])
    return torch.cat((target[..., :29], dq, gravity, target[..., 61:]), -1)


def recovery(goal, mem, poses, options):
    strength, start, duration, upright, initial = options.split(1, dim=1)
    clock = mem[:, :1] - 1 + torch.arange(10, device=mem.device)
    standing = torch.lerp(poses[:1], poses[1:], initial)
    standing[:, 29:58] = 0
    g = standing[:, 58:61]
    g[:, :2] *= 1 - upright
    g[:, 2] = torch.lerp(g[:, 2], -torch.ones_like(g[:, 2]), upright[:, 0])
    standing[:, 61:67] = 0
    # Only after a measured miss. No simulation label is available at inference.
    weight = strength * mem[:, 1:2]
    features = goal.reshape(-1, 10, 68)
    changed = transition(
        features,
        clock[:, :, None],
        start[:, None],
        duration[:, None],
        standing[:, None],
        weight[:, None],
    )
    active = (clock > start) & (mem[:, 1:2] > 0.5) & (strength > 0)
    return torch.where(active[..., None], changed, features).flatten(1)
