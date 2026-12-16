"""Simulated high-friction capture after measured thumb and finger opposition."""

import mujoco as mj
import numpy as np
import warp as wp

NAME = "o6_jug_no_slip"
HAND = "right_o6_hand_base_link"
JUG = "task_water_jug"
NECK = ("task_jug_neck_collar", "task_jug_neck", "task_jug_cap_lip", "task_jug_cap")
RULE = {
    "name": NAME,
    "target": 0.48,
    "measured": 0.35,
    "thumb": 0.15,
    "release": 0.26,
    "release_thumb": 0.09,
    "ticks": 2,
    "hardware_approved": False,
}


@wp.kernel
def measured(
    n: wp.array(dtype=int),
    world: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    table: wp.array2d(dtype=int),
    flags: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i < n[0] and world[i] >= 0 and dist[i] <= 0.0:
        j = table[geom[i][0], geom[i][1]]
        if j >= 0:
            wp.atomic_max(flags, world[i], j, 1.0)


def table(m):
    """Thumb and long fingers must both touch the neck/cap collision surfaces."""
    pairs = np.full((m.ngeom, m.ngeom), -1, np.int32)
    neck = [m.geom(n).id for n in NECK]
    for i, b in enumerate(m.geom_bodyid):
        name = m.body(b).name
        if not name.startswith("right_o6_"):
            continue
        if "thumb" in name:
            side = 0
        elif any(k in name for k in ("index", "middle", "ring", "pinky")):
            side = 1
        else:
            continue
        pairs[i, neck] = pairs[neck, i] = side
    return pairs


def closing(command, measured, opposed):
    return (
        opposed
        & (command[..., -4:].mean(-1) >= RULE["target"])
        & (measured[..., -4:].mean(-1) >= RULE["measured"])
        & (command[..., -5] >= RULE["thumb"])
        & (measured[..., -5] >= RULE["thumb"])
    )


def opening(command):
    return (command[..., -4:].mean(-1) < RULE["release"]) | (
        command[..., -5] < RULE["release_thumb"]
    )


def prepare_worlds(p):
    """Each world must own its captured anchor before any CUDA graph is recorded."""
    import warp as wp

    m = p.wmodel
    m.eq_data = wp.array(np.repeat(m.eq_data.numpy(), p.worlds, axis=0), dtype=m.eq_data.dtype)


class WarpJugGrasp:
    def __init__(self, e):
        import torch
        import warp as wp

        p = e.physics
        i = p.model.equality(NAME).id
        self.active = wp.to_torch(p.data.eq_active)[:, i]
        self.anchors = wp.to_torch(p.wmodel.eq_data)[:, i]
        self.hand = p.model.body(HAND).id
        self.neck = p.model.geom("task_jug_cap_lip").id
        self.jug = p.model.body(JUG).id
        self.rigid = bool(p.model.eq_type[i] == mj.mjtEq.mjEQ_WELD)
        self.local_anchor = self.anchors[:, 3:6] if self.rigid else self.anchors[:, :3]
        self.anchors[:, 3:6] = torch.as_tensor(p.model.geom_pos[self.neck], device=p.q.device)
        self.anchors[:, :3] = self.anchors[:, 3:6]
        self.fingers = e.qi[-6:]
        self.count = torch.zeros_like(e.i)
        self.table = wp.array(table(p.model), dtype=int)
        self.flags = wp.zeros((p.worlds, 2), dtype=float)
        e.settings["jug_grasp"] = RULE

    def reset(self, mask):
        self.active[mask] = False
        self.count[mask] = 0

    def step(self, p):
        import torch
        import warp as wp

        d = p.data
        self.flags.zero_()
        wp.launch(
            measured,
            dim=d.naconmax,
            inputs=[
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.table,
                self.flags,
            ],
        )
        hit = closing(p.target, p.q[:, self.fingers], wp.to_torch(self.flags).bool().all(1))
        self.count = (self.count + 1) * (hit & ~self.active)
        capture = self.count >= RULE["ticks"]
        rot = wp.to_torch(d.xmat)[:, self.hand]
        delta = wp.to_torch(d.geom_xpos)[:, self.neck] - p.x[:, self.hand]
        local = torch.bmm(delta.unsqueeze(1), rot).squeeze(1)
        self.local_anchor.copy_(torch.where(capture[:, None], local, self.local_anchor))
        if self.rigid:
            # Relative orientation of the jug in palm axes, scalar first.
            a, b = p.rot[:, self.hand], p.rot[:, self.jug]
            v = a[:, :1] * b[:, 1:] - b[:, :1] * a[:, 1:] - torch.cross(a[:, 1:], b[:, 1:], dim=1)
            rel = torch.cat(((a * b).sum(1, keepdim=True), v), dim=1)
            self.anchors[:, 6:10] = torch.where(capture[:, None], rel, self.anchors[:, 6:10])
        self.active.logical_and_(~opening(p.target))
        self.active.logical_or_(capture)


class JugGrasp:
    """Retain the measured neck anchor and optionally its orientation in the palm."""

    def __init__(self, m, d, bank):
        self.idx = m.equality(NAME).id
        self.hand = m.body(HAND).id
        self.neck = m.geom("task_jug_cap_lip").id
        self.anchor = m.eq_data[self.idx]
        self.jug = m.body(JUG).id
        self.rigid = m.eq_type[self.idx] == mj.mjtEq.mjEQ_WELD
        self.local_anchor = self.anchor[3:6] if self.rigid else self.anchor[:3]
        self.anchor[:3] = m.geom_pos[self.neck]
        self.anchor[3:6] = m.geom_pos[self.neck]
        self.fingers = bank["q"][-6:]
        self.d = d
        self.pairs = table(m)
        self.count = 0
        d.eq_active[self.idx] = False

    @property
    def active(self):
        return bool(self.d.eq_active[self.idx])

    def opposed(self):
        sides = 0
        for c in self.d.contact:
            side = self.pairs[c.geom1, c.geom2]
            if side >= 0 and c.dist <= 0 and c.efc_address >= 0:
                sides |= 1 << int(side)
        return sides == 3

    def local(self):
        return self.d.xmat[self.hand].reshape(3, 3).T @ (
            self.d.geom_xpos[self.neck] - self.d.xpos[self.hand]
        )

    def error(self):
        return float(np.linalg.norm(self.local() - self.local_anchor))

    def step(self, command):
        if self.active:
            if opening(command):
                self.d.eq_active[self.idx] = False
                self.count = 0
            return
        hit = closing(command, self.d.qpos[self.fingers], self.opposed())
        self.count = self.count + 1 if hit else 0
        if self.count >= RULE["ticks"]:
            self.local_anchor[:] = self.local()
            if self.rigid:
                mj.mju_mulQuat(
                    self.anchor[6:10],
                    self.d.xquat[self.hand] * [1, -1, -1, -1],
                    self.d.xquat[self.jug],
                )
            self.d.eq_active[self.idx] = True
