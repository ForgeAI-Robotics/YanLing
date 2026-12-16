"""Full-horizon curriculum for students already trained on short contact phases."""

import json

import torch

from .reset_geometry import turn_carrier, yaw_quat


def vary_heading(q, v, pivot, angle, task):
    """Canonicalize a yawed fixture by applying the inverse transform to its carrier."""
    if task == "jug":
        q[:, 61:65] = yaw_quat(q[:, 61:65], angle)
        return
    if task not in ("chair", "pedal"):
        raise ValueError(task)
    for pos, vel in [(0, 0), (60, 59)] if task == "pedal" else [(0, 0)]:
        turn_carrier(q[:, pos : pos + 7], v[:, vel : vel + 6], pivot, angle)


def collection_offset(length, capacity, prefill):
    """Keep the same update budget after collecting one on-policy horizon."""
    if prefill and capacity < length:
        raise ValueError("A full physical horizon must fit in replay")
    return max(0, length - 40) if prefill else 0


def weighted_indices(valid, priority, size):
    """Retain half uniform samples while increasing exposure to difficult phases."""
    m = size // 2
    uniform = valid[torch.arange(size - m, device=valid.device) % len(valid)]
    hard = torch.multinomial(priority[valid], m, replacement=True)
    return torch.cat((uniform, valid[hard]))


class FullCourse:
    def __init__(self, loop):
        self.loop = loop
        self.level = 0
        self.anchor = 8.0
        self.noise = 0.5
        loop.bank.train_ids = torch.arange(13, device=loop.t.device)
        self.complete = torch.zeros_like(loop.first)
        self.peak = torch.zeros_like(loop.t, dtype=torch.float32)
        self.effect = torch.zeros_like(self.peak)
        self.counts = torch.zeros((2, 5), device=loop.t.device)
        self.initial = torch.zeros(len(loop.t), 3, device=loop.t.device)
        self.start = 0
        self.disturbance_step = 0
        self.previous_updates = 0

    def disturbance_clock(self, updates, ramp):
        """Advance only on optimizer updates and avoid jumps on promotion."""
        if updates < self.previous_updates:
            raise ValueError("Update count moved backwards")
        cap = int(max(1, ramp) * (0.2, 0.5, 1.0)[self.level])
        self.disturbance_step = min(cap, self.disturbance_step + updates - self.previous_updates)
        self.previous_updates = updates
        return self.disturbance_step

    def restart_window(self, step):
        self.counts.zero_()
        self.start = step

    def reset_times(self, t):
        return torch.where(torch.rand_like(t.float()) < 0.60, 0, t)

    def perturb(self, mask, t):
        l = self.loop
        p = l.sim.p
        self.complete[mask] = t == 0
        self.peak[mask] = 0
        self.effect[mask] = 0
        k = torch.where(mask)[0][t == 0]
        q, v = p.q[k], p.v[k]
        pivot = l.sim.bin[k, :2] if l.bank.pedal else q[:, 58:60]
        angle = (torch.rand(len(k), device=q.device) - 0.5) * 0.21 * self.noise
        vary_heading(q, v, pivot, angle, l.args.task)
        p.q[k], p.v[k] = q, v
        self.initial[mask] = p.q[mask, 58:61]

    def observe(self, y, done):
        l = self.loop
        b = l.bank
        f = l.sim.fault.bool()
        q = l.sim.p.q
        self.peak = torch.maximum(self.peak, y[:, 42:71].abs().amax(1))
        if b.pedal:
            self.effect += (y[:, 129] > 1).float()
            inside = (q[:, 60:62] - l.sim.bin[:, :2]).norm(dim=1) < 0.115
            normal = (
                (self.effect >= 15)
                & inside
                & (q[:, 62] > 0.025)
                & (q[:, 62] < 0.535)
                & ~l.sim.active.bool()
            )
            fail = l.sim.active.bool()
        elif b.jug:
            lift = q[:, 60] - self.initial[:, 2]
            self.effect = torch.maximum(self.effect, lift)
            normal = l.sim.grasp.active.bool() & (lift > 0.25)
            fail = (self.effect < 0.10) & ~l.sim.grasp.active.bool()
        else:
            self.effect = (q[:, 58:60] - self.initial[:, :2]).norm(dim=1)
            normal = self.effect > 0.42
            fail = self.effect < 0.10
        end = l.t >= b.length - 1
        responded = (l.withdraw[:, 1] > 0.5) == f
        effect = torch.where(f, fail, normal) & responded & end
        stable = (
            (y[:, 2] > 0.61)
            & (y[:, 4:6].square().sum(1) < 0.012)
            & (y[:, 36:38].norm(dim=1) < 0.08)
            & end
        )
        smooth = self.peak < 8.0
        for i, group in enumerate((~f, f)):
            selected = self.complete & done & group
            self.counts[i] += torch.stack(
                [
                    selected.sum(),
                    (selected & end).sum(),
                    (selected & effect).sum(),
                    (selected & stable).sum(),
                    (selected & effect & stable & smooth).sum(),
                ]
            )
        if (l.it + 1) % 100 == 0 and l.it + 1 - self.start >= b.length:
            rows = self.counts.tolist()
            if min(a[0] for a in rows) >= 100:
                step = l.it + 1
                advance = (
                    self.level < 2
                    and all(
                        a[1] >= 0.8 * a[0] and a[2] >= 0.55 * a[0] and a[3] >= 0.60 * a[0]
                        for a in rows
                    )
                )
                with (l.out / "full_course.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "step": step,
                                "level": self.level,
                                "disturbance_step": self.disturbance_step,
                                "strength": float(l.sim.p.random.strength),
                                "normal": rows[0],
                                "fault": rows[1],
                                "advance": advance,
                            }
                        )
                        + "\n"
                    )
                self.restart_window(step)
                if advance:
                    self.level += 1
                    self.noise = (0.5, 0.8, 1.0)[self.level]
                    self.anchor = (8.0, 6.0, 5.0)[self.level]
                    if getattr(l.args, "dynamic_rate", False):
                        group = l.aopt.param_groups[0]
                        group["lr"] = max(1e-7, group["lr"] * 0.7)
                    else:
                        l.aopt.param_groups[0]["lr"] = l.args.actor_lr * (1.0, 0.7, 0.5)[self.level]
        return done
