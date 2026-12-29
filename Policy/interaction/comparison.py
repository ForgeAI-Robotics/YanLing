"""Require the shared world model for all interaction policy updates."""

import torch


def actor_input(x, blind):
    return torch.zeros_like(x) if blind else x


def run(trainer):
    if trainer.cfg.algorithm != "world":
        raise ValueError("Only the interaction world model can train a policy")
    return trainer.run()
