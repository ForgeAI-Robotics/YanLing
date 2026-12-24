"""Precompute valid cold starts outside the 50 Hz GPU collection loop."""

import numpy as np
import torch

from Policy.stance import StandingStart


class StanceBank:
    def __init__(self, model, bank, seed):
        starts = bank.q[:, 0]
        poses = []
        counts = []
        for clip, baseline in enumerate(starts.cpu().numpy()):
            solver = StandingStart(model, baseline, carry_paper=bank.pedal)
            levels = []
            accepted = []
            for scale in (0.5, 0.8, 1.0):
                # Use the same requests for both members of a fault pair.
                group = [baseline]
                for j in range(8):
                    q, _ = solver.sample(seed, 8 * (clip // 2) + j, scale=scale)
                    if q is not None:
                        group.append(q)
                accepted.append(len(group) - 1)
                levels.append(group + [baseline] * (9 - len(group)))
            counts.append(accepted)
            poses.append(levels)
        self.counts = torch.as_tensor(counts, device=starts.device)
        self.poses = torch.as_tensor(np.asarray(poses), device=starts.device, dtype=starts.dtype)
        self.metadata = {"per_clip": counts, "requests_per_level": 8, "scales": [0.5, 0.8, 1.0]}

    def apply(self, q, mask, clip, times, level):
        cold = times == 0
        ids = clip[cold]
        n = self.counts[ids, level]
        # One fifth of cold starts keep the demonstration stance.
        draw = torch.rand(len(ids), device=q.device)
        slot = torch.ceil(((draw - 0.2) / 0.8).clamp(0, 1) * n).long()
        q[torch.where(mask)[0][cold]] = self.poses[ids, level, slot]
