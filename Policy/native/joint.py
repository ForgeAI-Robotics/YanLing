"""Online 50 Hz collection, world updates and differentiable policy optimization."""

import time
from types import SimpleNamespace

import torch
from supermimic.imagination.objective import gae_targets, policy_objective
from torch import nn
from torch.nn import functional as F

from . import feedback as adaptation


def learn(loss, opt, cap):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], cap, error_if_nonfinite=True)
    opt.step()
    return norm


class JointTraining:
    """The runtime supplies the simulation, motor bank, networks and validation backend."""

    replay_floor = 0

    def reset(self, mask):
        s, b = self.sim, self.bank
        p = s.p
        n = int(mask.sum())
        if n == 0:
            return
        ids = b.train_ids[torch.randint(len(b.train_ids), (n,), device=self.t.device)]
        t = torch.randint(b.length - 40, (n,), device=self.t.device)
        t[torch.rand(n, device=self.t.device) < 0.35] = 0
        # Failure resets precede the decision. Never initialize on a post-fault response.
        t = torch.where(s.fault[mask], t % b.decision, t)
        if b.jug:
            # Start before closure. The contact constraint must be earned each episode.
            t = t % 156
            s.grasp.reset(mask)
        if self.student is not None:
            # Partial resets use only the initial observation to prime phase memory.
            t = t % self.student.decision
        if self.course:
            t = self.course.reset_times(t)
        from .history import paired_reset_indices

        clip, t = paired_reset_indices(
            ids,
            s.fault[mask],
            t,
            getattr(self.student, "delay", None) if b.pedal else None,
        )
        self.layout[mask] = ids
        self.t[mask] = t
        self.first[mask] = True
        self.withdraw[mask] = False
        if self.student is not None:
            memory = self.student.advance(
                self.student.sense(
                    b.x[clip, 0],
                    torch.zeros(n, 41, device=self.t.device),
                ),
                self.withdraw[mask, :-29] if self.args.radial_start else self.withdraw[mask],
            )
            if self.args.radial_start:
                # Before the branch decision the two slew states are identical.
                memory = torch.cat([memory, self.warm_history[3][t, clip]], 1)
            memory[:, 0] = t
            self.withdraw[mask] = memory
        self.last[mask] = 0
        self.prev[mask] = 0
        self.pre[mask] = 0
        if self.warm_history is not None:
            hist, last, prev, pre = self.warm_history
            self.hist[:, mask] = hist[t, :, clip].transpose(0, 1)
            self.last[mask] = last[t, clip]
            self.prev[mask] = prev[t, clip]
            self.pre[mask] = pre[t, clip]
        p.q[mask] = b.q[clip, t]
        p.v[mask] = b.v[clip, t]
        p.q[mask, 7:22] += torch.randn(n, 15, device=self.t.device) * 0.002
        if self.stances is not None:
            self.stances.apply(p.q, mask, clip, t, self.course.level)
        if self.args.robust:
            adaptation.reset_variation(self, mask, t)
            if self.args.full_course:
                self.course.perturb(mask, t)
            self.bias[mask] = 0.002 * torch.randn(n, 3, device=self.t.device)
        p.warm[mask] = 0
        p.random.reset(mask)
        p.random.gain[mask, 29:] = 1.0
        if b.pedal:
            s.active[mask] = b.held[clip, t].to(s.active.dtype)
            s.count[mask] = 0

    @torch.no_grad()
    def collect(self, sampler=None):
        s, b = self.sim, self.bank
        p = s.p
        p.random.env.time = self.t * 0.02
        p.random.env.reference_duration = (b.length - 100) * 0.02
        if self.args.full_course:
            ramp = int(p.random.env.settings["disturbance_ramp_updates"])
            tick = self.course.disturbance_clock(self.updates, ramp)
        else:
            tick = self.updates
        p.random.set_iteration(tick)
        p.random.apply_force()
        p.random.noise[:, 29:] = 0
        p.force.copy_(p.random.wrench)
        x = s.read()
        if self.student is not None:
            u, last, h, pre, next_memory = self.student.act(
                adaptation.observe(x, self.bias) if self.args.robust else x,
                self.last,
                self.hist,
                self.first if self.warm_history is None else self.t == 0,
                self.prev,
                self.pre,
                self.withdraw,
                sampler=sampler,
            )
            u[:, :29] += torch.randn_like(last) * 0.002
            u = u.clamp(b.lo, b.hi)
        else:
            self.withdraw = b.response(x, self.layout, self.t, self.withdraw)
            clip = 2 * self.layout + self.withdraw.long()
            u, last, h, pre = self.act(
                x,
                clip,
                self.t,
                self.last,
                self.hist,
                self.first,
                self.prev,
                self.pre,
                True,
            )
        valid = s.advance(u)
        y = s.read()
        valid &= y.isfinite().all(1) & (y[:, 42:71].abs().amax(1) < 100)
        done = (
            (self.t >= b.length - 1)
            | (y[:, 2] < 0.25)
            | (y[:, 4:6].square().sum(1) > 0.22)
            | ~valid
        )
        if self.course:
            done = self.course.observe(y, done)
        if sampler is not None:
            if not valid.all():
                raise ValueError("Invalid on-policy transition")
            sampler.record(self, x, y, u, pre, done)
        for key, a in {
            "x": x,
            "y": y,
            "a": (u - b.off) / b.scale,
            "t": self.t,
            "id": self.layout,
            "valid": valid,
            "first": self.first,
            "branch": self.withdraw,
            "prev": self.prev,
            "last": self.last,
            "pre": self.pre,
            "h": h[-1],
        }.items():
            if key not in self.buf:
                self.buf[key] = a.new_empty((self.args.capacity, *a.shape))
            self.buf[key][self.it % self.args.capacity].copy_(a)
        self.prev, self.last, self.hist, self.pre = u, last, h, pre
        if self.student is not None:
            self.withdraw = next_memory
        self.t += 1
        self.first.fill_(False)
        self.reset(done)
        self.it += 1
        return int(done.sum()), int((~valid).sum())

    def sample(self, k, prior=0):
        n = self.args.batch
        start = torch.randint(
            max(self.replay_floor, self.it - self.args.capacity) + prior,
            self.it - k + 1,
            (n * 3,),
            device=self.t.device,
        )
        env = torch.randint(len(self.t), (len(start),), device=self.t.device)
        times = (
            start[:, None] + torch.arange(-prior, k, device=self.t.device)
        ) % self.args.capacity
        q = times, env[:, None]
        ok = self.buf["valid"][q].all(1) & ~self.buf["first"][q][:, 1:].any(1)
        if prior:
            ok &= self.buf["t"][start % self.args.capacity, env] + 32 < self.bank.length
        valid = torch.where(ok)[0]
        if not len(valid):
            raise RuntimeError("no contiguous samples")
        if self.args.full_course:
            from .course import weighted_indices

            idx = times[:, -1], env
            speed = self.buf["y"][idx][:, 42:71].abs().amax(1)
            # Prioritize the approach to contact and the onset of fast corrections.
            tick = self.buf["t"][idx]
            risk = (speed.nan_to_num() - 4.5).clamp(0, 4)
            weight = 1 + 2 * risk + 2 * ((tick - self.bank.decision).abs() < 40)
            j = weighted_indices(valid, weight, n)
        else:
            j = valid[torch.arange(n, device=self.t.device) % len(valid)]
        return times[j], env[j]

    def dynamics(self):
        times, e = self.sample(8)
        q = times, e[:, None]
        x = self.buf["x"][times[:, 0], e]
        a, y = self.buf["a"][q], self.buf["y"][q]
        loss = 0
        for i in range(8):
            x = self.world(x, a[:, i], self.domain[e])
            err = self.world.error(x, y[:, i])
            loss += (
                sum(
                    F.smooth_l1_loss(z, torch.zeros_like(z))
                    for z in (err[:, :70], err[:, 70:114], err[:, 114:])
                )
                / 8
            )
        learn(loss, self.wopt, 1.0)
        return loss.detach()

    def step_reward(self, x, u, prev, ref, label, t, fault, drift):
        b = self.bank
        err = self.world.error(x, b.x[label, t])
        r = sum(torch.exp(-z.square().mean(1)) for z in (err[:, :70], err[:, 70:114], err[:, 114:]))
        r += torch.exp(-100 * (u - ref).square().mean(1)) - 0.2 * (u - prev).square().mean(1)
        if self.student is not None:
            # Keep the student near the paired motor solution as the world changes.
            tilt = x[:, 4:6].square().sum(1)
            rate = x[:, 42:71].abs().amax(1)
            r = (
                r
                - (self.course.anchor if self.course else 150) * drift
                - 10 * (tilt - 0.08).relu()
                - 0.05 * (rate - 7).relu().clamp(max=8)
            )
        if self.args.robust:
            r = r + adaptation.objective(b, x, b.x[label, t], u, prev, t, fault)
        if self.args.full_course:
            v = x[:, 42:71].abs()
            r = r - 0.12 * (v - 5.8).relu().clamp(max=5).topk(3, 1).values.mean(1)
            r = r - 0.4 * (u[:, :29] - prev[:, :29]).abs().amax(1).sub(0.12).relu()
        return r

    def imagine(self):
        b = self.bank
        times, e = self.sample(1, 10)
        ix = times[:, -1], e
        x, t, layout, branch, last, prev, pre = [
            self.buf[k][ix] for k in ("x", "t", "id", "branch", "last", "prev", "pre")
        ]
        h = self.buf["h"][times[:, :-1], e[:, None]].transpose(0, 1)
        self.world.requires_grad_(False)
        self.value.requires_grad_(False)
        vs = []
        rews = []
        deaths = []
        for i in range(32):
            if self.student is None:
                branch = b.response(x, layout, t, branch)
                clip = 2 * layout + branch.long()
            label = 2 * layout + self.sim.fault[e].long()
            ref = b.u[label, t]
            vs.append(torch.cat((x, ref), 1))
            drift = None
            if self.student is not None:
                u, last, h, pre, branch = self.student.act(x, last, h, t == 0, prev, pre, branch)
                target = torch.cat((pre, u[:, 29:]), 1).detach()
                obs = torch.cat((self.student.sense(x.detach(), prev.detach()), target), 1)
                drift = (self.actor(obs) - self.anchor(obs)).square().mean(1)
            else:
                u, last, h, pre = self.act(x, clip, t, last, h, t == 0, prev, pre, False)
            x = self.world(x, (u - b.off) / b.scale, self.domain[e])
            t = t + 1
            r = self.step_reward(x, u, prev, ref, label, t, self.sim.fault[e], drift)
            rews.append(r)
            deaths.append(
                torch.sigmoid((0.27 - x[:, 2]) * 45 + (x[:, 4:6].square().sum(1) - 0.2).relu() * 60)
            )
            prev = u
        vs.append(torch.cat((x, b.u[label, t]), 1))
        features = torch.stack(vs)
        death = torch.stack(deaths)
        survival = torch.cat((torch.ones_like(death[:1]), (1 - death).cumprod(0)))
        ro = SimpleNamespace(rewards=torch.stack(rews), survival=survival)
        values = self.value(features).squeeze(-1)
        loss = -policy_objective(ro, values[-1], 0.99) / 32
        grad = learn(loss, self.aopt, 1.0)
        self.world.requires_grad_(True)
        self.value.requires_grad_(True)
        targets = gae_targets(ro.rewards, death, values, 0.99, 0.95).flatten()
        v = features[:-1].detach().flatten(0, 1)
        for _ in range(5):
            for j in torch.randperm(len(v), device=self.t.device).chunk(4):
                learn(F.mse_loss(self.value(v[j]).flatten(), targets[j]), self.vopt, 1.0)
        self.updates += 1
        return float(-loss.detach()), float(grad)

    def run(self):
        schedule = None
        if self.args.dynamic_rate:
            schedule = self.make_schedule()
        start = time.monotonic()
        done = invalid = 0
        collection_only = self.args.prefill_ticks
        stop = self.args.steps + collection_only
        while self.it < stop:
            ends, bad = self.collect()
            done += ends
            invalid += bad
            if self.it % 10 == 0 or self.it == 1:
                print(
                    "collect",
                    self.it,
                    self.it * len(self.t),
                    "resets",
                    done,
                    "invalid",
                    invalid,
                    flush=True,
                )
            clock = self.it - collection_only
            if clock >= 40 and self.updates < ((clock - 39) * 2) // 5:
                losses = torch.stack([self.dynamics() for _ in range(10)])
                obj, grad = self.imagine()
                if self.updates <= 3 or self.updates % 10 == 0:
                    print(
                        "joint",
                        self.it,
                        self.updates,
                        "world",
                        float(losses.mean()),
                        "objective",
                        obj,
                        "grad",
                        grad,
                        "seconds",
                        time.monotonic() - start,
                        flush=True,
                    )
                if self.updates == 1 or self.updates % 50 == 0 or self.it == stop:
                    torch.save(
                        {
                            "actor": self.actor.state_dict(),
                            "world": self.world.state_dict(),
                            "critic": self.value.state_dict(),
                            "iteration": self.it,
                            "updates": self.updates,
                        },
                        self.out / "saving.tmp",
                    )
                    (self.out / "saving.tmp").replace(self.out / "latest.pt")
                    if getattr(self.args, "retain_actor_history", True):
                        torch.save(self.actor.state_dict(), self.out / f"actor_{self.updates}.pt")
                if schedule is not None:
                    refill = schedule.update(
                        self.it == stop or self.updates == (self.args.steps - 39) * 2 // 5
                    )
                    if refill:
                        collection_only += refill
                        stop += refill
