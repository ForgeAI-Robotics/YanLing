"""Bound stored ankle position error during a support transition."""

import numpy as np

from .reference import ease


class AnkleBrake:
    """Reduce the motor request in the direction of fast ankle motion before slew limiting.

    The measured state, PD gains, torque limits and independent replay stay unchanged.
    """

    def __init__(self, policy, model, side, window, *, margin=0.32, onset=1.5):
        if side not in ("left", "right") or not 0.10 <= margin <= 0.70 or not 0 <= onset <= 4:
            raise ValueError("Invalid ankle governor parameters")
        self.policy = policy
        self.kp, self.kd, self.effort = policy.kp, policy.kd, policy.effort
        self.joint = model.joint(side + "_ankle_pitch_joint").qposadr[0]
        self.window = window
        self.margin = margin
        self.onset = onset

    def create_tracking(self, qpos, times, clock, root, addresses, velocities):
        nominal = self.policy.create_tracking(qpos, times, clock, root, addresses, velocities)
        a, b, c, d = self.window
        if not 0 <= a < b <= c < d < len(qpos) or not np.allclose(np.diff(times), 0.02):
            raise ValueError("Invalid braking window or clock")
        t = np.arange(len(qpos))
        w = ease((t - a) / (b - a)) * ease((d - t) / (d - c))
        (idx,) = np.flatnonzero(addresses == self.joint)

        def track(i, data, twist):
            target = nominal(i, data, twist)
            if w[i]:
                v = data.qvel[velocities[idx]]
                excess = abs(v) - self.onset
                if excess > 0:
                    sign = np.sign(v)
                    delta = (target[idx] - data.qpos[self.joint]) * sign
                    bound = self.margin + 0.12 * max(0, 5 - abs(v))
                    target[idx] -= sign * w[i] * min(1.0, excess / 1.75) * max(0, delta - bound)
            return target

        return track
