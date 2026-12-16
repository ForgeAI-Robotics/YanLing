"""HumanX low-domain-randomization adapter for native MuJoCo/Warp motors.

Static model variants recompute MuJoCo constraint weights after mass/COM edits.
Motor variation is applied BEFORE torque clipping, never as an unbounded force.
"""

import types

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp


@wp.kernel
def randomized_pd(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    qi: wp.array(dtype=int),
    vi: wp.array(dtype=int),
    kp: wp.array(dtype=float),
    kd: wp.array(dtype=float),
    limit: wp.array(dtype=float),
    gain: wp.array3d(dtype=float),
    noise: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
):
    w, j = wp.tid()
    torque = (
        kp[j] * gain[w, j, 0] * (target[w, j] - q[w, qi[j]])
        - kd[j] * gain[w, j, 1] * v[w, vi[j]]
        + noise[w, j] * limit[j]
    )
    ctrl[w, j] = wp.clamp(torque, -limit[j], limit[j])


class DomainRandomization:
    def __init__(self, env, seed):
        self.env = env
        p = env.physics
        m = p.model
        self.rng = np.random.default_rng(seed)
        device = p.q.device
        self.gain = torch.ones(env.num_envs, 41, 2, device=device)
        self.noise = torch.zeros(env.num_envs, 41, device=device)
        self.default_offset = torch.zeros(env.num_envs, 41, device=device)
        self.wrench = torch.zeros_like(p.force)
        self.strength = float(env.settings.get("disturbance_initial_strength", 1.0))
        self.age = torch.zeros(env.num_envs, device=device, dtype=torch.long)
        self.next_force = torch.zeros_like(self.age)
        self.next_push = torch.zeros_like(self.age)
        self.torso = m.body("torso_link").id
        pelvis = m.body("pelvis").id
        robot = np.flatnonzero(m.body_rootid == pelvis)
        # Per-world fixed physical randomization, as in upstream environment creation.
        # Cache 128 coherent variants to avoid thousands of CPU MjData constructions.
        fields = (
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_subtreemass",
            "body_invweight0",
            "dof_invweight0",
            "actuator_acc0",
        )
        original = {name: getattr(m, name).copy() for name in fields}
        variants = {name: [] for name in fields}
        meaninertia = []
        scratch = mujoco.MjData(m)
        for _ in range(128):
            scale = self.rng.uniform(0.9, 1.1, len(robot))
            m.body_mass[:] = original["body_mass"]
            m.body_inertia[:] = original["body_inertia"]
            m.body_ipos[:] = original["body_ipos"]
            m.body_mass[robot] *= scale
            m.body_inertia[robot] *= scale[:, None]
            m.body_ipos[pelvis] += self.rng.uniform([-0.025, -0.05, -0.05], [0.025, 0.05, 0.05])
            mujoco.mj_setConst(m, scratch)
            for name in fields:
                variants[name].append(getattr(m, name).copy())
            meaninertia.append(m.stat.meaninertia)
        for name, value in original.items():
            getattr(m, name)[:] = value
        mujoco.mj_setConst(m, scratch)
        choices = self.rng.integers(128, size=env.num_envs)
        self.variant_ids = choices.tolist()
        for name in fields:
            old = getattr(p.wmodel, name)
            new = np.array(variants[name])[choices]
            setattr(p.wmodel, name, wp.array(new, dtype=old.dtype, device=old.device))
        p.wmodel.stat.meaninertia = wp.array(
            np.array(meaninertia)[choices], dtype=float, device=p.data.qpos.device
        )
        friction = np.repeat(m.geom_friction[None], env.num_envs, axis=0)
        contact_geoms = np.flatnonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        coefficients = self.rng.uniform(0.5, 1.25, env.num_envs)
        friction[:, contact_geoms, 0] = coefficients[:, None]
        p.wmodel.geom_friction = wp.array(friction, dtype=wp.vec3, device=p.data.qpos.device)
        self.friction = coefficients.tolist()
        self.gain_wp = wp.from_torch(self.gain)
        self.noise_wp = wp.from_torch(self.noise)
        randomizer = self

        def advance(physics):
            for _ in range(physics.substeps):
                wp.launch(
                    randomized_pd,
                    dim=(physics.worlds, 41),
                    inputs=[
                        physics.data.qpos,
                        physics.data.qvel,
                        physics.target_wp,
                        *physics.pd_arrays,
                        randomizer.gain_wp,
                        randomizer.noise_wp,
                    ],
                    outputs=[physics.data.ctrl],
                )
                mjw.step(physics.wmodel, physics.data)

        p._advance = types.MethodType(advance, p)
        p.reset_graph = None
        p.graph = None
        p.forward()
        p._advance()
        wp.synchronize()
        with wp.ScopedCapture() as capture:
            p._advance()
        p.graph = capture.graph

    def reset(self, mask, **kwargs):
        n = int(mask.sum())
        device = self.env.physics.q.device
        self.gain[mask] = 0.9 + 0.2 * torch.rand(n, 41, 2, device=device)
        self.default_offset[mask] = -0.01 + 0.02 * torch.rand(n, 41, device=device)
        self.age[mask] = 0
        self.next_force[mask] = torch.randint(50, 101, (n,), device=device)
        self.next_push[mask] = torch.randint(50, 251, (n,), device=device)
        self.wrench[mask] = 0

    def set_iteration(self, iteration):
        if "disturbance_fixed_strength" in self.env.settings:
            self.strength = float(self.env.settings["disturbance_fixed_strength"])
            return
        start = float(self.env.settings.get("disturbance_initial_strength", 1.0))
        ramp = max(1, int(self.env.settings.get("disturbance_ramp_updates", 1)))
        self.strength = min(1.0, start + (1.0 - start) * iteration / ramp)

    def apply_force(self):
        p = self.env.physics
        self.age += 1
        self.noise.uniform_(-0.1 * self.strength, 0.1 * self.strength)
        active = self.age >= self.next_force
        # A control-step external force event; repeated at the configured 1–2 s interval.
        self.wrench.zero_()
        scale = torch.where(self.env.time >= self.env.reference_duration, 50.0, 20.0)
        from supermimic.kinematics.rotations import quat_apply

        local = (
            (torch.rand(self.env.num_envs, 3, device=p.q.device) * 2 - 1)
            * scale[:, None]
            * active[:, None]
            * self.strength
        )
        self.wrench[:, self.torso, :3] = quat_apply(p.rot[:, self.torso], local)
        self.next_force[active] = self.age[active] + torch.randint(
            50, 101, (int(active.sum()),), device=p.q.device
        )
        push = self.age >= self.next_push
        p.v[push, :3] += (torch.rand(int(push.sum()), 3, device=p.q.device) - 0.5) * self.strength
        p.v[push, 3:6] += (
            (torch.rand(int(push.sum()), 3, device=p.q.device) * 2 - 1) * 0.52 * self.strength
        )
        self.next_push[push] = self.age[push] + torch.randint(
            50, 251, (int(push.sum()),), device=p.q.device
        )
