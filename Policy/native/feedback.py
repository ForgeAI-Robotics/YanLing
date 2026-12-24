"""Robustness curriculum for paired autonomous BONES policies."""

import torch


def reset_variation(loop, mask, t):
    b = loop.bank
    q = loop.sim.p.q
    k = torch.where(mask)[0][t == 0]
    n = len(k)
    if n == 0:
        return
    # Perturb relative placement at rest only. Move a held paper with its carrier.
    course = getattr(loop, "course", None)
    scale = course.noise if course else 1.0
    xy = (torch.rand(n, 2, device=q.device) - 0.5) * 0.024 * scale
    q[k, :2] += xy
    if b.pedal:
        q[k, 60:62] += xy
    if getattr(loop, "stances", None) is not None:
        # Independent hip/ankle jitter would invalidate the fitted foot poses.
        return
    roll, pitch = (torch.rand(2, n, device=q.device) - 0.5) * 0.016 * scale
    m = loop.sim.p.model
    for side, sign in (("left", 1), ("right", -1)):
        for axis, val in (("roll", roll), ("pitch", pitch)):
            for link, d in (("hip", sign), ("ankle", -sign)):
                j = m.joint(f"{side}_{link}_{axis}_joint").qposadr[0]
                q[k, j] += d * val


def observe(x, bias):
    noisy = x.clone()
    noisy[:, 115:118] += bias + 0.001 * torch.randn_like(bias)
    noisy[:, 7:36] += 0.0005 * torch.randn_like(x[:, 7:36])
    noisy[:, 39:42] += 0.002 * torch.randn_like(bias)
    return noisy


def objective(b, x, ref, u, prev, t, fault):
    # The privileged pair label and future reference are training targets only.
    q = x[:, 7:36]
    violation = torch.maximum(b.lo[:29] + 0.012 - q, q - b.hi[:29] + 0.012).relu().amax(1)
    speed = (x[:, 42:71].abs().amax(1) - 6.6).relu()
    change = ((u[:, :29] - prev[:, :29]).abs().amax(1) - 0.18).relu()
    quality = 3 * violation.clamp(max=0.2) + 0.08 * speed.clamp(max=6) + change
    if b.jug:
        # Track the measured elbow, wrist and finger response during closure, then lift.
        arm = (q - ref[:, 7:36]).square().index_select(1, b.right_arm).mean(1)
        grip = (x[:, b.fingers[-6:]] - ref[:, b.fingers[-6:]]).square().mean(1)
        progress = torch.exp(-400 * (x[:, 117] - ref[:, 117]).square())
        contact = torch.exp(-80 * arm - 30 * grip)
        score = 0.6 * (t >= 125) * contact + 0.6 * (t >= 195) * progress
    elif b.pedal:
        score = 0.8 * (t >= 55) * torch.exp(-3 * (x[:, 129] - ref[:, 129]).square())
    else:
        score = 0.8 * (t >= 90) * torch.exp(-80 * (x[:, 115:117] - ref[:, 115:117]).square().sum(1))
    recovery = torch.exp(-20 * x[:, 4:6].square().sum(1) - 3 * x[:, 36:38].square().sum(1))
    return score - quality + 0.6 * (t > b.length - 100) * recovery * (1 + fault.float())
