"""Build 50 Hz proposals from a verified video reconstruction, before simulation."""

import numpy as np
from scipy.interpolate import interp1d

from Video2Sim.simulation.g1 import JOINT_NAMES


def ease(t):
    z = np.clip(t, 0, 1)
    return z * z * (3 - 2 * z)


def resample(model, t, q):
    clock = np.arange(round(t[-1] * 50) + 1) / 50.0
    g = interp1d(t, q, axis=0)(np.minimum(clock, t[-1]))
    for j in range(model.njnt):
        if model.jnt_type[j] == 0:
            k = model.jnt_qposadr[j] + 3
            g[:, k : k + 4] /= np.linalg.norm(g[:, k : k + 4], axis=1, keepdims=True)
    return g


def chair_intent(model, ref, profile):
    """Apply a reach seed and add a smooth withdrawal and standing tail."""
    n = len(ref)
    clock = np.arange(n + 80) / 50.0
    w = np.interp(clock[:n], [0.5, 2.1, 9.1, 10.3], [0, 1, 1, 0])
    x = profile["reach"]
    g = ref.copy()

    def change(name, value):
        joint = model.joint(name + "_joint")
        k = joint.qposadr[0]
        g[:, k] = np.clip(g[:, k] + value * w, *joint.range)

    for side, sign in [("right", 1), ("left", -1)]:
        for name, v in zip(
            (
                "shoulder_pitch",
                "shoulder_roll",
                "elbow",
                "wrist_pitch",
                "hip_pitch",
                "knee",
                "ankle_pitch",
            ),
            (x[0], x[1] * sign, x[2], x[3], x[5], x[6], -(x[5] + x[6])),
            strict=True,
        ):
            change(side + "_" + name, v)
    change("waist_pitch", x[4])
    g = np.vstack([g, np.repeat(g[-1:], 80, axis=0)])
    lead, duration, weight, bend = profile["withdraw"]
    a = ease((clock - clock[n - 1] + lead) / duration)
    b = ease((clock - clock[n - 1] + lead - 0.14) / duration)
    for name in JOINT_NAMES:
        k = model.joint(name).qposadr[0]
        blend = a if any(part in name for part in ("shoulder", "elbow", "wrist")) else b * weight
        g[:, k] += blend * (ref[0, k] - g[:, k])
        if "elbow" in name:
            g[:, k] += bend * 4 * a * (1 - a)
    g[:, 2] += b * (ref[0, 2] - g[:, 2])
    return g


def withdraw(command, idx, decision, spec):
    """Leave the policy preview unchanged through the observation of the obstruction."""
    duration, height = spec
    start = decision + 12
    if not 0 < decision < start < len(command) or duration <= 0:
        raise ValueError("Invalid decision or withdrawal window")
    out = command.copy()
    out[start:] = command[start]
    weight = ease((np.arange(len(out)) - start) / duration)[:, None]
    out[:, idx] += weight * (command[-1, idx] - out[:, idx])
    out[:, idx[[11, 12]]] -= np.sin(np.pi * weight) * height
    return out
