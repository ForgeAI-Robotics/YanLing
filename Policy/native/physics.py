"""Floating-base MuJoCo Warp with fixed fault worlds and per-world perturbations."""

from types import SimpleNamespace

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from .randomization import DomainRandomization


class Physics:
    def __init__(self, task, worlds, fixture):
        wp.init()
        wp.set_device("cuda:0")
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        self.model, self.meta, self.bank = fixture
        self.worlds = worlds
        m = self.model
        self.substeps = round(0.02 / m.opt.timestep)
        self.wmodel = mjw.put_model(m)
        if "jug_grasp" in self.meta:
            from .grasp import prepare_worlds

            prepare_worlds(self)
        self.fault = np.arange(worlds) % 5 == 4
        if self.meta.get("source_mode") == "direct" and "padding" not in self.meta:
            self.fault[:] = False
        if task == "pedal":
            ranges = np.repeat(m.jnt_range[None], worlds, 0)
            ranges[self.fault, m.joint("lid_hinge").id, 1] = 0.03
            self.wmodel.jnt_range = wp.array(ranges, dtype=wp.vec2)
        if task == "chair":
            loss = np.repeat(m.dof_frictionloss[None], worlds, 0)
            loss[self.fault, 57:59] = 250
            self.wmodel.dof_frictionloss = wp.array(loss, dtype=float)
        self.data = mjw.make_data(m, nworld=worlds, nconmax=384, nccdmax=224, njmax=1024)
        for name, field in [
            ("q", "qpos"),
            ("v", "qvel"),
            ("x", "xpos"),
            ("rot", "xquat"),
            ("force", "xfrc_applied"),
            ("warm", "qacc_warmstart"),
            ("ctrl", "ctrl"),
        ]:
            setattr(self, name, wp.to_torch(getattr(self.data, field)))
        self.target = torch.zeros(worlds, 41, device="cuda")
        self.target_wp = wp.from_torch(self.target)
        self.pd_arrays = [
            wp.array(self.bank[k], dtype=int if k in ["q", "v"] else float)
            for k in ("q", "v", "kp", "kd", "limit")
        ]
        # Compile graphs at a valid stance, away from coincident default mesh origins.
        initial = self.bank["initial_q"][0]
        self.q[:] = torch.as_tensor(initial, device="cuda")
        self.target.copy_(self.q[:, self.bank["q"]])
        self.random = DomainRandomization(
            SimpleNamespace(
                physics=self,
                num_envs=worlds,
                settings={
                    "disturbance_initial_strength": 0.05,
                    "disturbance_ramp_updates": 2500,
                },
            ),
            1337,
        )
        # Preserve the original high-friction O6 and object surfaces during randomization.
        friction = wp.to_torch(self.wmodel.geom_friction)
        selected = [
            j
            for j, b in enumerate(m.geom_bodyid)
            if m.body(b).name not in ["left_ankle_roll_link", "right_ankle_roll_link", "world"]
        ]
        friction[:, selected] = torch.as_tensor(
            m.geom_friction[selected], dtype=torch.float32, device="cuda"
        )
        self.forward()

    def forward(self):
        if self.reset_graph is None:
            mjw.forward(self.wmodel, self.data)
            wp.synchronize()
            with wp.ScopedCapture() as c:
                mjw.forward(self.wmodel, self.data)
            self.reset_graph = c.graph
        wp.capture_launch(self.reset_graph)
