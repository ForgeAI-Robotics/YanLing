"""Fit an internal low-rank intent and an object response separator from paired demonstrations."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from supermimic.kinematics.rotations import (
    heading_quat,
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
)
from torch import nn

from Video2Sim.simulation.boneseed import goal_windows

from .bank import verify
from .recovery import check_recovery_horizon, recovery


def visible(task, x, last, fingers, desk):
    heading = heading_quat(x[:, 3:7])
    pos = quat_apply_inverse(heading, x[:, 115:118] - x[:, :3])
    axis = torch.zeros_like(pos)
    axis[:, 2 if task == "jug" else 0] = 1
    direction = quat_apply_inverse(heading, quat_apply(x[:, 118:122], axis))
    obj = [pos, direction[:, :2]]
    if task == "pedal":
        obj.extend([x[:, 128:130], quat_apply_inverse(heading, x[:, 130:133] - x[:, :3])])
    elif task == "chair":
        obj.extend([x[:, 128:129], quat_apply_inverse(heading, desk - x[:, :3])])
    return torch.cat(
        [
            x[:, 7:36],
            x[:, 42:71] * 0.1,
            projected_gravity(x[:, 3:7]),
            x[:, 39:42] * 0.25,
            x[:, fingers],
            last,
            *obj,
        ],
        dim=-1,
    )


def net(width, out):
    return nn.Sequential(
        nn.Linear(width, 256),
        nn.SiLU(),
        nn.Linear(256, 128),
        nn.SiLU(),
        nn.Linear(128, out),
    )


def features(task, z):
    p = z[:, 117:]
    if task == "jug":
        return p[:, :2], p[:, :3]
    if task == "pedal":
        return p[:, [0, 1, 3, 4]], p[:, 6:7]
    d = p[:, 6:8] - p[:, :2]
    radius = d.norm(dim=1, keepdim=True).clamp_min(1e-5)
    return torch.cat([p[:, :2], d / radius], 1), radius


def mix(s, centers, scale):
    return torch.softmax(-0.5 * ((s[:, None] - centers) / scale).square().sum(-1), dim=-1)


class Student(nn.Module):
    def __init__(
        self, task, rank, folder, controller, bank, measured_body=False, jug_recovery=False
    ):
        super().__init__()
        self.task = task
        folder = Path(folder)
        meta, records, _, self.digest = verify(folder, task)
        self.base = torch.jit.load(
            str(controller),
            map_location="cpu",
        ).eval()
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.width = 117 + {"jug": 5, "chair": 9, "pedal": 10}[task]
        self.actor = net(self.width + 41, 41)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

        def buf(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))

        ids = meta["joint_addresses"]
        assert np.array_equal(ids, bank["q"])
        self.register_buffer(
            "fingers",
            torch.tensor([71 + list(meta["finger_addresses"]).index(j) for j in ids[29:]]),
        )
        for k, v in [
            ("off", meta["action_offset"]),
            ("scale", meta["action_scale"]),
            ("desk", meta["desk"]),
            ("lo", meta["limits"][:, 0]),
            ("hi", meta["limits"][:, 1]),
            ("kp", bank["kp"][:29]),
            ("kd", bank["kd"][:29]),
            ("cap", bank["limit"][:29]),
        ]:
            buf(k, v)
        index = json.loads((folder / "staging/index.json").read_text())
        data = []
        rates = []
        delays = []
        brakes = []
        for entry in sorted(index["cases"], key=lambda a: a["case"]):
            if task == "pedal":
                if "decision" not in entry:
                    directory = (
                        folder / "staging" / entry["records"][0]["motor_path"]
                    ).parent.parent
                    report = next(
                        d / "report.json"
                        for d in (directory, directory.parent)
                        if (d / "report.json").is_file()
                    )
                    settings = next(
                        r
                        for r in json.loads(report.read_text())
                        if r["case"] == entry["case"] and r["passed"]
                    )
                else:
                    settings = entry
                delays.append(settings.get("decision", 92))
                brakes.append(settings.get("withdrawal_bound", 0.245))
            for i, r in enumerate(entry["records"]):
                with np.load(folder / "staging" / r["motor_path"]) as z:
                    g = z["command"]
                    g = np.vstack([g, np.repeat(g[-1:], 100, axis=0)])
                    if jug_recovery:
                        check_recovery_horizon(task, len(g), len(z["targets"]))
                    hand_target = g[:, ids[29:]]
                    if measured_body:
                        g = z["qpos"]
                        if len(g) != len(hand_target):
                            raise ValueError("Measured trajectory and motor horizon differ")
                    goal = goal_windows(
                        g[:, :3],
                        Rotation.from_quat(np.roll(g[:, 3:7], -1, axis=1)),
                        g[:, ids[:29]],
                        self.base.default_pos.numpy(),
                    )
                    data.append(np.c_[goal[:, :68], hand_target])
                    if not i:
                        rates.append(min(0.245, abs(np.diff(z["targets"][:, :29], axis=0)).max()))
        # Learn a common temporal subspace across the entire paired set.
        a = torch.tensor(np.array(data), dtype=torch.double)
        self.length = a.shape[1]
        self.rank = rank
        mat = a.transpose(0, 1).flatten(1)
        temporal = torch.linalg.eigh(mat @ mat.T)[1][:, -rank:]
        self.temporal = nn.Parameter(temporal.contiguous())
        factors = (temporal.T @ a).reshape(13, 2, rank * 80)
        self.coeff = nn.Parameter(factors.flatten(1))
        self.error = float(((temporal @ (temporal.T @ mat) - mat) ** 2).mean().sqrt())
        self.decision = {"jug": 192, "chair": 145, "pedal": 90}[task]
        signals = []
        for t in [0, self.decision]:
            x = torch.tensor(
                np.stack(
                    [
                        r["physical"][delays[i // 2] if t and delays else t]
                        for i, r in enumerate(records)
                    ]
                ),
                dtype=torch.float32,
            )
            scene, signal = features(task, self.sense(x, torch.zeros(len(records), 41)))
            if not t:
                buf("centers", scene[::2])
            signals.append(signal)
        buf("radius", [0.006, 0.006] + ([] if task == "jug" else [0.026, 0.026]))
        buf("rates", np.array(rates)[:, None])
        matrix = mix(self.centers, self.centers, self.radius)
        self.register_buffer("project", torch.linalg.pinv(matrix.double(), rtol=1e-6))
        buf("delay", np.array(delays or [self.decision] * 13)[:, None])
        buf("brakes", np.array(brakes or rates)[:, None])
        # Learn the separator using only the sensed object displacement at contact.
        f = self.response_feature(signals[0], signals[1])
        pos, neg = f[::2], f[1::2]
        w = pos.mean(0) - neg.mean(0)
        w = w / w.norm().clamp_min(1e-8)
        left = (pos @ w).min()
        right = (neg @ w).max()
        self.margin = float(left - right)
        if self.margin <= 0:
            raise ValueError((task, self.margin, pos, neg))
        buf("direction", w)
        buf("bias", (left + right) / 2)
        buf("gain", 40 / (left - right))
        self.memsize = 2 + scene.shape[-1] + signal.shape[-1]
        self.dim = scene.shape[-1]
        self.jug_recovery = jug_recovery
        if jug_recovery:
            paired = self.coeff.view(13, 2, self.rank, 80)[:, 1]
            poses = (self.temporal[[-1, 0]] @ paired).mean(0)[:, :68]
            self.register_buffer("poses", poses.detach().float().contiguous())
            self.register_buffer("options", torch.tensor([[1.0, 300, 120, 0.5, 0.5]]))

    def sense(self, x, prev):
        z = visible(self.task, x, (prev - self.off) / self.scale, self.fingers, self.desk)
        if getattr(self, "blind_actor", False):
            # Hold the prior at the central layout and hide all current object channels.
            z = z.clone()
            z[:, 117:] = 0
            z[:, 117:119] = self.centers[0, :2]
            if self.task == "pedal":
                z[:, 120:122] = self.centers[0, 2:]
        return z

    def response_feature(self, start, now):
        if self.task == "chair":
            return start - now
        return now

    def advance(self, z, mem):
        scene, signal = features(self.task, z)
        t = mem[:, :1]
        initial = torch.where(t == 0, torch.cat((scene, signal), 1), mem[:, 2:])
        f = self.response_feature(initial[:, self.dim :], signal)
        prob = torch.sigmoid((self.bias - f @ self.direction[:, None]) * self.gain)
        blend = mix(initial[:, : self.dim], self.centers, self.radius).double() @ self.project
        when = (blend.float() @ self.delay).round().clamp(70, 200)
        miss = torch.where(t == when, prob, mem[:, 1:2])
        if getattr(self, "blind_actor", False):
            miss = torch.zeros_like(miss)
        return torch.cat((t + 1, miss, initial), 1)

    def intent(self, mem):
        blend = mix(mem[:, 2 : 2 + self.dim], self.centers, self.radius).double() @ self.project
        choice = mem[:, 1:2].double()
        # Combine the two learned mode projections. No input trajectory or scene id.
        w = (blend @ self.coeff).view(-1, 2, self.rank * 80)
        w = torch.lerp(w[:, 0], w[:, 1], choice).view(-1, self.rank, 80)
        times = (mem[:, :1].long() - 1 + torch.arange(10, device=mem.device)).clamp(
            0, self.length - 1
        )
        motion = torch.bmm(self.temporal[times], w).float()
        body = motion[:, :, :68].flatten(1)
        if self.jug_recovery:
            body = recovery(body, mem, self.poses, self.options)
        return (
            body,
            motion[:, 0, 68:],
            (blend.float() @ self.rates).clamp(0.09, 0.245),
            blend.float(),
        )

    def act(self, x, last, h, first, prev, pre, mem, sensed=None, sampler=None):
        state = x[:, :71].clone()
        state[:, :3] = 0
        state[:, 36:39] = 0
        z = self.sense(x, prev) if sensed is None else sensed
        prior = prev[:, :29]
        if getattr(self, "carry_target", False):
            prior = mem[:, -29:]
            mem = mem[:, :-29]
        mem = self.advance(z, mem)
        goal, hand, rate, blend = self.intent(mem.detach())
        raw, body, h = self.base(state, last, h, first, goal)
        target = torch.cat((body, hand), 1)
        features = torch.cat((z, target), 1)
        logits = self.actor(features)
        if sampler is not None:
            logits = sampler(features, logits)
        cmd = target + 0.07 * torch.tanh(logits)
        inner = torch.where(first[:, None], cmd[:, :29], cmd[:, :29].clamp(pre - rate, pre + rate))
        u = inner
        if self.task == "pedal":
            dt = mem[:, :1] - 1 - (blend @ self.delay).round()
            speed = (blend @ self.brakes).clamp(0.1, 0.245)
            u = torch.where(
                (dt > 0) & (dt <= 42) & (mem[:, 1:2] > 0.5),
                inner.clamp(prior - speed, prior + speed),
                inner,
            )
        if self.task == "chair":
            center = x[:, 7:36] + x[:, 42:71] * self.kd / self.kp
            radius = 0.95 * self.cap / self.kp
            u = inner.clamp(center - radius, center + radius)
            u = torch.where(first[:, None], u, u.clamp(prior - rate, prior + rate))
        if getattr(self, "carry_target", False):
            mem = torch.cat([mem, u], 1)
        return (
            torch.cat((u, cmd[:, 29:]), 1).clamp(self.lo, self.hi),
            raw,
            h,
            inner,
            mem,
        )

    def forward(self, x, last, h, first, prev, pre, mem):
        return self.act(
            x,
            last,
            h,
            first,
            prev,
            pre,
            torch.where(first[:, None], torch.zeros_like(mem), mem),
        )
