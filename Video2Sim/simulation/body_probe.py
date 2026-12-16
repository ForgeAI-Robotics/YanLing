"""Paired body-only tracking on a plane before O6 fitting and scene registration."""

import mujoco
import numpy as np

from .o6 import PositionControl


def make_probe(robot, policy, profile, times):
    spec = mujoco.MjSpec.from_file(str(robot))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1])
    model = spec.compile()
    model.opt.timestep = 0.002
    pelvis = model.body("pelvis").id
    clock = np.asarray(times) - times[0]

    def execute(reference):
        servo = PositionControl(model, profile)
        controller = policy(model, reference, clock, servo)
        data = mujoco.MjData(model)
        data.qpos[:] = reference[0]
        mujoco.mj_forward(model, data)
        states = []
        for timestamp, pose in zip(clock, reference, strict=True):
            while data.time + 1e-7 < timestamp:
                previous = data.time
                controller.apply(data)
                servo.apply(data, pose)
                mujoco.mj_step(model, data)
                if data.time <= previous or not np.isfinite(data.qpos).all():
                    return np.asarray(states)
            if data.xmat[pelvis, 8] < 0.5 or data.xpos[pelvis, 2] < 0.25:
                break
            states.append(data.qpos.copy())
        return np.asarray(states)

    return execute
