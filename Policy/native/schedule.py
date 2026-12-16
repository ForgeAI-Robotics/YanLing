"""Validate immutable candidates while collecting the next physical transitions."""

import json
from concurrent.futures import ThreadPoolExecutor

import torch

from .adaptive_rate import next_rate, verdict


class Schedule:
    def __init__(self, l, baseline, validate):
        self.validate = validate

        self.l = l
        self.ceiling = 1e-5
        self.flat = False
        self.best_step = 0

        self.pool = ThreadPoolExecutor(1)
        self.pending = None
        b = l.bank
        x = b.x[:, 1:-1].flatten(0, 1)
        prev = b.u[:, :-1].flatten(0, 1)
        target = b.u[:, 1:].flatten(0, 1)
        self.inputs = torch.cat((l.student.sense(x, prev), target), 1)[::4].detach()
        self.prev = self.probe()
        self.save("best")
        self.best = baseline if baseline is not None else validate(l.out, 0)
        verdict(self.best, self.best)
        self.event("initial", scores=self.best)

    @torch.no_grad()
    def probe(self):
        return 0.07 * self.l.actor(self.inputs).tanh()

    def event(self, kind, **fields):
        row = dict(
            update=self.l.updates,
            event=kind,
            lr=self.l.aopt.param_groups[0]["lr"],
            ceiling=self.ceiling,
            best_step=self.best_step,
            **fields,
        )
        with (self.l.out / "schedule.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("schedule", row, flush=True)

    def save(self, name):
        l = self.l
        dst = l.out / (name + ".pt")
        torch.save(
            {
                k: getattr(l, k).state_dict()
                for k in ("actor", "world", "value", "aopt", "wopt", "vopt")
            },
            dst.with_suffix(".tmp"),
        )
        dst.with_suffix(".tmp").replace(dst)

    def finish(self):
        step, future = self.pending
        scores = future.result()
        self.pending = None
        action = verdict(self.best, scores)
        l = self.l
        lr = l.aopt.param_groups[0]["lr"]
        self.flat = action == "flat"
        if action == "rollback":
            state = torch.load(l.out / "best.pt", map_location="cpu", weights_only=True)
            for k, v in state.items():
                getattr(l, k).load_state_dict(v)
            self.ceiling = max(1e-7, min(self.ceiling * 0.65, lr * 0.5))
            l.aopt.param_groups[0]["lr"] = self.ceiling
            self.prev = self.probe()
            l.replay_floor = l.it
            if getattr(l, "course", None) is not None:
                l.course.restart_window(l.it)
            l.first.fill_(True)
            l.reset(l.first.clone())
        elif action == "improved":
            self.best_step = step
            self.best = scores
            (l.out / "candidate.pt").replace(l.out / "best.pt")
            self.ceiling = min(1e-5, self.ceiling * 1.2)
        self.event(action, evaluated=step, scores=scores)
        return action

    def update(self, final):
        l = self.l
        if l.updates % 10 == 0:
            y = self.probe()
            shift = (y - self.prev).abs().amax(1).quantile(0.95).item()
            if not torch.isfinite(y).all():
                raise FloatingPointError("Nonfinite actor probes")
            self.prev = y
            group = l.aopt.param_groups[0]
            before = group["lr"]
            group["lr"] = next_rate(before, shift, self.ceiling, self.flat)
            self.event("adapt", previous=before, shift_p95_rad=shift)
        due = l.updates % 100 == 0 or final
        if self.pending and (due or self.pending[1].done()) and self.finish() == "rollback":
            if final:
                self.pool.shutdown()
                return 0
            ticks = l.bank.length if getattr(l, "course", None) is not None else 40
            self.event("refill", replay_floor=l.it, ticks=ticks)
            return ticks
        if due:
            self.save("candidate")
            self.pending = (l.updates, self.pool.submit(self.validate, l.out, l.updates))
            if final:
                self.finish()
                self.pool.shutdown()
