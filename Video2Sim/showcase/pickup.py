"""Free-body pickup from a stand. No object weld or root assistance."""

import json
import os
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import physical
from .standing import payload

HEIGHT = {"monitor": 0.825, "luggage": 0.775, "parcel": 0.815}
X = 0.410
LEAD = 25
# Wrist offset and clearance, vertical inset, flexion, ankle bias, horizontal
# shift, arm preload, lift and turn scales for the approved source sequences.
PARAMETERS = {
    "monitor": [0.152, 0.024, 0.026, 0.73, 0.016, -0.032, 0.031, 0.91, 0.74],
    "luggage": [0.133, 0.027, 0.037, 0.78, 0.012, -0.018, 0.04, 0.91, 0.74],
    "parcel": [0.14, 0.027, 0.034, 0.78, 0.012, -0.024, 0.027, 0.91, 0.74],
}


def support(name):
    level = HEIGHT[name] + min(p[2] - s[2] for s, p, _ in payload(name))
    yield (0.161, 0.33, 0.018), (X, 0, level - 0.018), (0.76, 0.63, 0.49)
    for x in [-1, 1]:
        for y in [-1, 1]:
            yield (
                (0.016, 0.016, (level - 0.036) / 2),
                (X + x * 0.129, y * 0.293, (level - 0.036) / 2),
                (0.24, 0.32, 0.43),
            )


def scene(name):
    def vec(a):
        return " ".join(map(str, a))

    shapes = "".join(
        f'<geom name="stand{i}" type="box" size="{vec(s)}" pos="{vec(p)}" friction="1.05 .005 .001" solref=".005 1"/>'
        for i, (s, p, _) in enumerate(support(name))
    )
    return physical.scene_xml(name).replace("</worldbody>", shapes + "</worldbody>")


@lru_cache(None)
def model(name):
    path = Path(os.environ["T"]) / (name + ".mjb")
    if path.exists() and path.stat().st_mtime > max(
        Path(__file__).stat().st_mtime,
        Path(physical.__file__).stat().st_mtime,
        Path(__file__).with_name("standing.py").stat().st_mtime,
        physical.ROBOT.stat().st_mtime,
    ):
        return mj.MjModel.from_binary_path(str(path))
    m = mj.MjModel.from_xml_string(scene(name))
    mj.mj_saveModel(m, str(path))
    return m


def smooth(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def plan(name, offset, gap, top, angle, ankle, dx, scale=1.0, turn=1.0):
    m = model(name)
    work = Path(os.environ["T"])
    row = json.loads((work / f"{name}_source.json").read_text())
    with (
        np.load(work / f"{name}_source.npz") as src,
        np.load(work / "mainline" / name / "05_hand_retarget/robot_hands.npz") as motion,
    ):
        q = motion["qpos"].copy()
        c = src["object"]
        p = src["joints"]
        b = src["body"]
    # Interpolate only unreachable UMR arm solutions at the actuator limits.
    for j in [22, 40]:
        angles = q[:, j : j + 7]
        bounds = m.jnt_range[j - 6 : j + 1]
        valid = ((angles > bounds[:, 0] + 0.015) & (angles < bounds[:, 1] - 0.015)).all(1)
        if valid.sum() < 5:
            raise ValueError(f"Insufficient interior arm poses in {name}")
        for col in angles.T:
            col[:] = np.interp(np.arange(len(q)), np.flatnonzero(valid), col[valid])
    onset = row["both"] - row["start"]
    release = row["release"] - row["start"]
    t = np.arange(len(c))
    level = np.median(c[:onset, 2])
    h = gaussian_filter1d(c[:, 2] - level, 2)
    h = np.maximum(h - 0.004, 0)
    lift = h / h.max()
    flight = np.flatnonzero(lift > 0.025)
    left, right = flight[0], flight[-1]
    # Contact ramps span the annotated interval and allow load transfer on landing.
    load = smooth((t - onset + 2) / min(11, left - onset + 1)) * smooth(
        (release + 3 - t) / min(12, release + 2 - right)
    )
    rel = np.einsum("nji,nj->ni", b, c - p[:, 0])
    active = smooth(lift / 0.35)
    yaw = active * turn * 0.45 * np.tanh(4 * (rel[:, 1] - np.mean(rel[onset:left, 1])))
    yaw += 0.3 * active * np.clip(q[:, 19] - np.median(q[:, 19]), -0.14, 0.14)
    reach = X + dx + active * 0.05 * np.tanh((rel[:, 0] - np.mean(rel[onset:left, 0])) * 7)
    z = HEIGHT[name] + scale * lift * {"monitor": 0.298, "luggage": 0.267, "parcel": 0.319}[name]
    center = np.stack([reach * np.cos(yaw), reach * np.sin(yaw), z], 1)
    q[:, 20:22] = (
        np.clip(q[:, 20:22] - np.median(q[:, 20:22], axis=0), -0.1, 0.1) * 0.17 * active[:, None]
    )
    # Use the off-contact human wrist distances for the reach and withdrawal.
    wrist = np.linalg.norm(p[:, 20:22] - c[:, None], axis=-1)
    arm = np.zeros((len(c), 2, 3))
    for k, s in enumerate([1, -1]):
        far = smooth((onset + 1 - t) / (onset + 1)) + smooth(
            (t - release - 1) / (len(c) - release - 2)
        )
        diff = wrist[:, k] - np.median(wrist[onset:left, k])
        reach_off = 0.68 * far + 0.32 * np.clip(diff / 0.23, 0, 1) * smooth(far * 3)
        arm[:, k, 0] = -0.175 * reach_off
        arm[:, k, 1] = s * (0.097 * smooth((far + 0.01) * 4) + 0.014 * reach_off)
        arm[:, k, 2] = -0.098 * reach_off

    def pad(a):
        return np.pad(
            gaussian_filter1d(a, 1.7, axis=0), [(LEAD, 6)] + [(0, 0)] * (a.ndim - 1), mode="edge"
        )

    load = pad(load)
    qref = physical.targets(m, pad(center), pad(yaw), offset, gap, top, 0.01, pad(q), pad(arm))
    # Put the free object on its plinth, independent of the desired wrist offset.
    qref[:LEAD, -7:-4] = [X, 0, HEIGHT[name]]
    fitted = pad(q)
    for j in [29, 47]:
        # Retain measured per-finger differences. Adapt common flexion and
        # preload to support the free object and open at the recorded release.
        digits = fitted[:, j + 3 : j + 11 : 2]
        pattern = digits - digits.mean(1, keepdims=True)
        variation = digits.mean(1) - np.median(digits[load > 0.95])
        qref[:, j] = 0.07 + (0.20 + 0.31 * fitted[:, j]) * load
        qref[:, j + 1] = 0.035 + (0.095 + 0.38 * fitted[:, j + 1]) * load
        qref[:, j + 2] = qref[:, j + 1] * 2.29
        qref[:, j + 3 : j + 11 : 2] = (
            0.015
            + 0.12 * digits * (1 - load[:, None])
            + (angle + 0.74 * pattern + 0.26 * variation[:, None]) * load[:, None]
        )
        qref[:, j + 4 : j + 11 : 2] = qref[:, j + 3 : j + 11 : 2] * 0.89
    qref[:, [11, 17]] += smooth(np.arange(len(load)) / 18)[:, None] * ankle
    return qref, load, LEAD + left, LEAD + right


def run(job):
    name, offset, gap, top, angle, ankle, dx, pressure, *etc = job
    ref, load, a, b = plan(name, offset, gap, top, angle, ankle, dx, *etc)
    m = model(name)
    q, h, ctrl = physical.run(m, ref, pressure, load)
    frames = slice(a + 6, b - 6)
    error = np.linalg.norm(q[frames, -7:-4] - ref[frames, -7:-4], axis=1)
    rise = q[:, -5] - HEIGHT[name]
    flight = (np.arange(len(h)) * 0.06 > a + 5) & (np.arange(len(h)) * 0.06 < b - 5)
    touch = h[:, 3:5].all(1)
    contact = np.flatnonzero(touch)
    score = {
        "job": job,
        "min_z": q[:, 2].min(),
        "tilt": np.rad2deg(h[:, 5].max()),
        "lift": rise.max(),
        "drift": np.linalg.norm(q[-1, -7:-4] - [X, 0, HEIGHT[name]]),
        "air_error": error.max(),
        "depth": -h[:, 1].min() * 1000,
        "grip": touch[flight].mean(),
        "start": float(contact[0] * 0.06 - LEAD) if len(contact) else -1.0,
        "stop": float(contact[-1] * 0.06 - LEAD) if len(contact) else -1.0,
        "curl": q[frames, 32:40:2].mean(),
        "released": float(not touch[-1]),
        "pdepth": -h[:, 6].min() * 1000,
    }
    return score, q, h, ctrl, ref, load
