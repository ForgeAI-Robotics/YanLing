"""BONES scene adapter for on-policy collection in MuJoCo Warp."""

import json

import mujoco as mj
import numpy as np
import torch
import warp as wp

from Video2Sim.simulation.g1 import JOINT_NAMES, body_motors

from .physics import Physics


def fixture(task, folder, xml, profile):
    m = mj.MjModel.from_xml_path(str(xml))
    index = json.loads((folder / "staging/index.json").read_text())
    entry = next(a for a in index["cases"] if a["case"] == 0)
    with np.load(folder / "staging" / entry["records"][0]["motor_path"]) as z:
        start = z["qpos"][0]
    with np.load(folder / "staging" / entry["records"][0]["file"]) as z:
        if task != "jug":
            m.body("bin" if task == "pedal" else "desk").pos[:] = (
                z["physical"][0, 115:118] if task == "pedal" else z["desk"]
            )
        addresses = z["joint_addresses"]
        fingers = z["finger_addresses"]
    mj.mj_setConst(m, mj.MjData(m))
    q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    if not np.array_equal(q, addresses) or m.nu != 41 or not np.isclose(m.opt.timestep, 0.002):
        raise ValueError("Expected the 41-motor G1/O6 order at a 2 ms simulation step")
    native = [JOINT_NAMES.index(m.joint(m.dof_jntid[a - 1]).name) for a in q[:29]]
    if profile in ("boneseed", "native_pd"):
        from Video2Sim.simulation.boneseed import boneseed_motors

        kp, kd, effort = boneseed_motors(profile=profile)
    elif profile == "legacy":
        _, kp, kd, effort = body_motors()
    else:
        raise ValueError(profile)
    gains = {
        "q": q,
        "v": q - 1,
        "kp": np.r_[kp[native], np.full(12, 4.0)],
        "kd": np.r_[kd[native], np.full(12, 0.08)],
        "limit": np.r_[effort[native], np.full(12, 0.6)],
        "fingers": fingers,
        "initial_q": start[None],
    }
    if not np.allclose(m.actuator_gainprm[:, 0], 1.0):
        raise ValueError("Expected unit torque actuators")
    gains["limit"] = np.minimum(
        gains["limit"],
        np.where(m.actuator_ctrllimited, abs(m.actuator_ctrlrange).min(1), np.inf),
    )
    return (
        m,
        dict(
            source_mode="direct",
            clips=["initial"],
            padding=0,
            **({"jug_grasp": True} if task == "jug" else {}),
        ),
        gains,
    )


def valid_transitions(nefc, limit, overflow):
    return (nefc < limit) & (overflow == 0)


class Sim:
    def __init__(self, task, count, scene):
        if task not in ("pedal", "chair", "jug"):
            raise ValueError(task)
        self.task = task
        self.p = p = Physics(task, count, scene)
        self.qi = torch.tensor(p.bank["q"], device="cuda").long()
        self.f = torch.tensor(p.bank["fingers"], device="cuda").long()
        self.fault = torch.tensor(p.fault, device="cuda")
        if task == "jug":
            from .grasp import WarpJugGrasp

            self.physics = p
            self.settings = {}
            self.i = torch.zeros(count, device="cuda", dtype=torch.long)
            self.grasp = WarpJugGrasp(self)
        if task == "pedal":
            index = p.model.equality("right_o6_pregrasped_paper").id

            self.active = wp.to_torch(p.data.eq_active)[:, index]
            self.count = torch.zeros(count, device="cuda", dtype=torch.long)
            self.bin = torch.as_tensor(
                np.r_[p.model.body("bin").pos, p.model.body("bin").quat, np.zeros(6)],
                device="cuda",
                dtype=torch.float,
            ).expand(count, -1)

    def advance(self, cmd):
        p = self.p
        p.target.copy_(cmd)
        if self.task == "pedal":
            op = (cmd[:, -4:].mean(1) < 0.40) & (p.q[:, self.qi[-4:]].mean(1) < 0.50)
            self.count = torch.where(op, self.count + 1, 0)
            self.active[self.count >= 2] = 0
        if self.task == "jug":
            self.grasp.step(p)
        # Warp ORs diagnostics across substeps. Isolate this 20 ms interval.
        overflow = wp.to_torch(p.data.overflow)
        overflow.zero_()
        wp.capture_launch(p.graph)
        if int(wp.to_torch(p.data.nacon)[0]) >= p.data.naconmax:
            raise RuntimeError("contact overflow")
        return valid_transitions(wp.to_torch(p.data.nefc), p.data.njmax, overflow)

    def read(self):
        return self.encode(self.p.q, self.p.v)

    def encode(self, q, v):
        shape = q.shape[:-1]
        q = q.reshape(-1, q.shape[-1])
        v = v.reshape(-1, v.shape[-1])
        x = [
            q[:, :7],
            q[:, self.qi[:29]],
            v[:, :6],
            v[:, self.qi[:29] - 1],
            q[:, self.f],
            v[:, self.f - 1],
        ]
        if self.task == "pedal":
            x.extend(
                [
                    self.bin[:1].expand(len(q), -1),
                    q[:, [59, 58, 60, 61, 62]],
                    v[:, [58, 57, 59, 60, 61]],
                ]
            )
        elif self.task == "jug":
            x.extend([q[:, 58:65], v[:, 57:63]])
        else:
            x.extend([q[:, 58:65], v[:, 57:63], q[:, 65:66], v[:, 63:64]])
        return torch.cat(x, 1).reshape(*shape, -1)
