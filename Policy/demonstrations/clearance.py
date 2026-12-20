"""Plan a bimanual reach over a support without changing object coordinates."""

from dataclasses import dataclass

import numpy as np

from .palm import PalmResidual
from .reference import ease


@dataclass(frozen=True)
class Approach:
    """Two raised wrist waypoints, expressed relative to the starting base."""

    heading_deg: float
    height_m: float
    start_height_m: float
    start_half_width_m: float
    half_width_m: float
    finish_tick: int
    start_forward_m: float = -0.04

    def propose(self, model, policy, command, layout, pivot, paths, params):
        """Lift first, then interpolate to the two layout-relative palm targets."""
        p = np.asarray(params, float)
        if (
            p.shape != (6,)
            or not np.isfinite(p).all()
            or not np.isfinite(list(vars(self).values())).all()
        ):
            raise ValueError("Expected six finite clearance controls and a finite approach")
        forward, peak, elbow, along, inward, up = np.clip(
            p, [0.05, 19, 0.10, -0.055, -0.02, -0.02], [0.26, 46, 0.57, 0.055, 0.02, 0.02]
        )
        end = self.finish_tick
        if (
            not peak + 10 < end < len(command)
            or not 0 < self.start_height_m < self.height_m
            or min(self.start_half_width_m, self.half_width_m) <= 0
            or set(paths) != {"left", "right"}
        ):
            raise ValueError("Invalid approach geometry or clock")

        def axis(angle):
            a = np.deg2rad(angle)
            return np.array([np.cos(a), np.sin(a), 0])

        front = axis(self.heading_deg)
        lateral = axis(self.heading_deg + 90.0)
        cmd = command.copy()
        t = np.arange(len(cmd))
        rise = ease((t - 1) / peak)[:, None]
        blend = ease((t - peak + 5) / (end - peak + 5))[:, None]
        gate = ease(t / 21) * ease((end - 8 - t) / 24)
        result = {}
        for side, (goal, frame, weight) in paths.items():
            if (
                np.shape(goal) != (len(cmd), 3)
                or np.shape(frame) != (3, 3)
                or np.shape(weight) != (len(cmd),)
            ):
                raise ValueError("Grasp and approach must share the control clock")
            sign = 1 if side == "left" else -1
            axes = layout.rotation().as_matrix() @ frame
            target = layout.points(goal, pivot)
            start = front * self.start_forward_m + lateral * self.start_half_width_m * sign
            start += np.r_[cmd[0, :2], self.start_height_m]
            high = front * forward + lateral * self.half_width_m * sign
            high += np.r_[cmd[0, :2], self.height_m]
            path = start + (high - start) * rise
            path += (target - path) * blend
            path += along * axes[:, 2] + inward * axes[:, 0]
            path[:, 2] += up
            result[side] = (path, axes, weight)
            for name, delta in (("shoulder_pitch", elbow), ("elbow", -2.1 * elbow)):
                index = model.joint(f"{side}_{name}_joint").qposadr[0]
                cmd[:, index] += delta * gate
        return PalmResidual(policy, model, result), cmd
