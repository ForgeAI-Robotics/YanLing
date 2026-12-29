"""Use repeated development trials to separate selection from training rollback."""

import math
from collections import Counter

from .reward_curriculum import STAGES, physical_rates

REPEATS = 3


def aggregate(task, reports):
    if len(reports) != REPEATS or len({r["iteration"] for r in reports}) != 1:
        raise ValueError("Expected three reviews of one candidate")
    paper = task == "paper"
    key, passed = ("clip", "paper_deposit_success") if paper else ("name", "passed")
    counts = Counter()
    totals = []
    averages = dict.fromkeys(STAGES, 0.0)
    for report in reports:
        total, rates = physical_rates(task, report)
        rows = report["trials"]
        if paper and {r[key] for r in rows} != {f"reference_{i:04d}" for i in range(51)}:
            raise ValueError("Unexpected development references")
        if any(type(r[passed]) is not bool for r in rows) or sum(r[passed] for r in rows) != total:
            raise ValueError("Inconsistent trial outcomes")
        counts.update(r[key] for r in rows if r[passed])
        totals.append(total)
        for stage in STAGES:
            averages[stage] += rates[stage] / REPEATS
    return {
        "iteration": reports[0]["iteration"],
        "complete": sum(totals),
        "total": REPEATS * len(rows),
        "repeats": totals,
        "consistent": sorted(k for k, n in counts.items() if n == REPEATS),
        "majority": sorted(k for k, n in counts.items() if n >= 2),
        "rates": averages,
    }


class RepeatedCourse:
    def __init__(self, task):
        self.task = task
        self.champion = None
        self.regressions = self.streak = self.level = 0
        self.weights = dict.fromkeys(STAGES, 1.0)
        self.restart = 0

    def update(self, reports):
        row = aggregate(self.task, reports)
        current = self.champion
        baseline = current is None
        old = row if baseline else current
        gain = row["complete"] - old["complete"]
        margin = max(2, math.ceil(0.03 * row["total"]))
        stable = len(row["consistent"]) - len(old["consistent"])
        majority = len(row["majority"]) - len(old["majority"])
        # A one-off success is not a protected case. Require repeatable gains.
        changed = sum(
            a > b for a, b in zip(sorted(row["repeats"]), sorted(old["repeats"]), strict=True)
        )
        promote = baseline or (gain >= margin and stable >= 0 and majority >= 0 and changed >= 2)
        if promote:
            self.champion = row
        worse = gain <= -math.ceil(0.10 * row["total"]) and majority < 0
        self.regressions = self.regressions + 1 if worse else 0
        rollback = self.regressions >= 2
        if rollback:
            self.restart = row["iteration"]
            self.regressions = 0
        rates = row["rates"]
        focus = next((k for k in STAGES if rates[k] < 0.85), None)
        if worse or rates["grasp"] < 0.7:
            self.level = max(0, self.level - 1)
            self.streak = 0
        elif rates["grasp"] >= 0.85 and rates["press"] >= 0.85:
            self.streak += 1
            if self.streak >= 2:
                self.level = min(2, self.level + 1)
                self.streak = 0
        else:
            self.streak = 0
        for k in STAGES:
            target = 1.4 if k == focus else (0.9 if rates[k] >= 0.9 else 1.0)
            self.weights[k] = round(
                self.weights[k] + max(-0.1, min(0.1, target - self.weights[k])), 2
            )
        return dict(
            **row,
            promote=promote,
            rollback=rollback,
            gain=gain,
            margin=margin,
            lost=sorted(set(old["consistent"]) - set(row["consistent"])),
            regression_streak=self.regressions,
            restart=self.restart,
            level=self.level,
            focus=focus or "joint",
            weights=self.weights.copy(),
        )

    def actor_lr(self, tick, length, base_lr):
        phase = min(1.0, max(0, tick - self.restart) / length)
        peak = 0.75 if self.restart else 1.0
        return base_lr * (0.25 + (peak - 0.25) * (1 + math.cos(math.pi * phase)) / 2)

    def residual_settings(self, tick, length):
        # Keep a narrow trust region for a controller already near the ceiling.
        progress = min(1.0, max(0, tick - self.restart) / length)
        if self.champion["complete"] >= 0.9 * self.champion["total"]:
            progress *= 0.25
        return 0.05 + 0.20 * progress, 0.02 + 0.08 * progress, 0.20 - 0.15 * progress
