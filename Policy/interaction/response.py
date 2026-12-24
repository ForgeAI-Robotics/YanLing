"""Recheck actual lid travel until release starts, independently in each episode."""

import torch


class ReleaseMonitor:
    def __init__(self, closed, required=3):
        if required < 1:
            raise ValueError("Expected a positive dwell")
        self.closed = closed
        self.required = required
        self.streak = torch.zeros_like(closed[:, 0], dtype=torch.long)
        self.started = torch.zeros_like(self.streak, dtype=torch.bool)
        self.waited = self.started.clone()

    def filter(self, action, lid, release):
        ready = torch.isfinite(lid) & (lid >= 0.65)
        self.streak = torch.where(ready, self.streak + 1, 0)
        self.started |= release & (self.streak >= self.required)
        wait = release & ~self.started
        self.waited |= wait
        return torch.cat(
            (action[:, :35], torch.where(wait[:, None], self.closed, action[:, 35:])), 1
        )
