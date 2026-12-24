"""Collect free-base transitions at the native BONES-SEED control frequency."""

import mujoco
import numpy as np
import torch

from Video2Sim.simulation.g1 import CONTROL_HZ, JOINT_NAMES, MotorReplay
from Video2Sim.simulation.o6 import PositionControl


def object_state(data, objects, joints):
    """Pelvis-heading coordinates retain gravity alignment under body tilt."""
    base = data.body("pelvis")
    x, y = base.xmat.reshape(3, 3)[:2, 0]
    norm = np.hypot(x, y)
    if norm < 1e-6:
        raise ValueError("Undefined pelvis heading")
    c, s = x / norm, y / norm
    inverse = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    features = []
    for name in objects:
        obj = data.body(name)
        features.extend(inverse @ (obj.xpos - base.xpos))
        features.extend((inverse @ obj.xmat.reshape(3, 3))[:, :2].ravel())
    return np.r_[features, data.qpos[joints]]


class Scene:
    def __init__(self, folder, profile):
        m = self.model = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
        self.objects = sorted(
            m.body(i).name
            for i in range(1, m.nbody)
            if m.body(i).name.startswith("object_") and m.body_parentid[i] == 0
        )
        if not self.objects:
            raise ValueError("No object roots in scene")
        self.joints = sorted(
            m.joint(i).name
            for i in range(m.njnt)
            if m.joint(i).name.startswith("object_")
            and m.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        )
        self.bind(profile)
        with np.load(folder / "reference.npz") as ref, np.load(folder / "replay.npz") as replay:
            self.ref, self.times = ref["qpos"], ref["time_s"]
            actual = replay["qpos"]
            if (
                actual.shape != (len(self.times), m.nq)
                or self.ref.shape != actual.shape
                or not np.array_equal(self.times, replay["time_s"])
                or not np.all(np.diff(self.times) > 0)
                or not np.isfinite(actual).all()
            ):
                raise ValueError("Inconsistent constrained replay")
        self.prepare_goals(actual)

    def bind(self, profile):
        m = self.model
        self.object_idx = [int(m.joint(name).qposadr[0]) for name in self.joints]
        if profile.get("sides") != ["left", "right"]:
            raise ValueError("Expected both O6 hands in left/right order")
        self.servo = PositionControl(m, profile)
        self.names = JOINT_NAMES + self.servo.names
        ids = [m.joint(name).id for name in self.names]
        self.q, self.v = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
        self.limits = m.jnt_range[ids]
        self.twist = m.jnt_dofadr[m.body("pelvis").jntadr[0]]
        self.spec = {
            "objects": self.objects,
            "joints": self.joints,
            "motors": list(self.names),
            "limits": self.limits.tolist(),
            "servo": profile,
        }
        self.substeps = 10
        m.opt.timestep = 1 / (CONTROL_HZ * self.substeps)

    def prepare_goals(self, actual):
        m = self.model
        self.times = self.times - self.times[0]
        self.clock = np.arange(int(self.times[-1] * CONTROL_HZ) + 1) / CONTROL_HZ
        data = mujoco.MjData(m)
        goals = []
        for k, q in enumerate(actual):
            data.qpos[:] = q
            a, b = max(0, k - 1), min(k + 1, len(actual) - 1)
            mujoco.mj_differentiatePos(
                m, data.qvel, self.times[b] - self.times[a], actual[a], actual[b]
            )
            mujoco.mj_forward(m, data)
            goal = self.observe(data)
            goal[:41] = self.ref[k, self.q]
            goals.append(goal)
        self.goals = np.stack([np.interp(self.clock, self.times, x) for x in np.array(goals).T], 1)

    def observe(self, data):
        base = data.body("pelvis")
        return np.r_[
            data.qpos[self.q],
            data.qvel[self.v] / 5,
            base.xmat[6:9],
            data.qvel[self.twist + 3 : self.twist + 6] / 5,
            base.xpos[2],
            object_state(data, self.objects, self.object_idx),
        ]

    @torch.no_grad()
    def collect(self, base, actor, noise, rng, *, observer=None, start=None):
        m = self.model
        body = MotorReplay(m, base, self.ref, self.times, self.servo)
        data = mujoco.MjData(m)
        data.qpos[:] = self.ref[0] if start is None else start
        mujoco.mj_forward(m, data)
        states, actions, nominal = [self.observe(data)], [], []
        device = actor.limit.device
        target = data.qpos.copy()
        unstable = 0
        for i, goal in enumerate(self.goals[1:]):
            body.apply(data)
            prior = np.r_[body.reference, goal[29:41]]
            delta = (
                actor(
                    *(
                        torch.as_tensor(x, device=device, dtype=torch.float32)
                        for x in (states[-1], goal, prior)
                    )
                )
                .cpu()
                .numpy()
            )
            u = np.clip(prior + delta + rng.normal(0, noise, 41), *self.limits.T)
            body.reference = u[:29]
            target[self.servo.addresses] = u[29:]
            for _ in range(self.substeps):
                body.apply(data)
                self.servo.apply(data, target)
                mujoco.mj_step(m, data)
            mujoco.mj_forward(m, data)
            if not np.isclose(data.time, self.clock[i + 1]) or not np.isfinite(data.qpos).all():
                raise FloatingPointError("Invalid simulation transition")
            states.append(self.observe(data))
            nominal.append(prior)
            actions.append(u)
            if observer is not None:
                observer(data)
            z = data.body("pelvis").xpos[2]
            up = data.body("pelvis").xmat[8]
            unstable = unstable + 1 if z < min(0.52, goal[88] - 0.14) or up < 0.5 else 0
            if z < 0.22 or up < 0.342 or unstable >= 6:
                break
        return tuple(map(np.asarray, (states, actions, nominal, self.goals[1 : len(states)])))
