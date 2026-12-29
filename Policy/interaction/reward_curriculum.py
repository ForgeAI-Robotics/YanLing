"""Adjust reward weights using successive closed-loop physics evaluations."""

STAGES = ("grasp", "press", "deposit", "balance")


class RewardCurriculum:
    def __init__(self, task="paper"):
        self.task = task
        self.weights = dict.fromkeys(STAGES, 1.0)
        self.streak = dict.fromkeys(STAGES, 0)
        self.best_complete = 0

    def update(self, report):
        complete, rates = physical_rates(self.task, report)
        n = len(report["trials"])
        self.best_complete = max(self.best_complete, complete)
        regression = (self.best_complete - complete) / n >= 5 / 51
        focus = next((k for k in STAGES if rates[k] < 0.85), None)
        for stage, rate in rates.items():
            if regression:
                self.streak[stage] = 0
                self.weights[stage] = 1.0
            elif stage == focus:
                self.streak[stage] = 0
                self.weights[stage] = round(min(1.4, self.weights[stage] + 0.1), 2)
            elif rate < 0.85:
                self.streak[stage] = 0
                self.weights[stage] = 1.0
            elif rate >= 0.90:
                self.streak[stage] += 1
                if self.streak[stage] >= 2:
                    self.weights[stage] = round(max(0.8, self.weights[stage] - 0.10), 2)
            else:
                self.streak[stage] = 0
        return {
            "iteration": report["iteration"],
            "total": n,
            "focus": "reset" if regression else (focus or "joint"),
            "complete": complete,
            "rates": rates,
            "weights": self.weights.copy(),
            "restored_for_regression": regression,
        }


def physical_rates(task, report):
    """Feedback uses development cases only, never the final intervention panel."""
    rows = report["trials"]
    n = len(rows)
    if task == "paper":
        if n != 51 or any(report.get(key) for key in ("blocked", "perturbed", "mask_objects")):
            raise ValueError("Expected 51 unperturbed development clips")
        counts = (
            sum(
                r["grasp_frames"] >= 0.85 * r["expected_grasp_frames"]
                and not r.get("ground_drop_during_hold", False)
                for r in rows
            ),
            sum(r["lid_opened_by_right_foot"] for r in rows),
            sum(r["released_after_opening"] and r["final_settled_frames"] >= 15 for r in rows),
            sum(not r["fell"] and r["final_stable_frames"] >= 15 for r in rows),
        )
        complete = (
            report["paper_deposit_success_count"]
            if "paper_deposit_success_count" in report
            else report["successful"]
        )
    else:
        from .conditions import validation_cases

        if (
            report["mode"] != "validation"
            or report["task"] != task
            or [r["name"] for r in rows] != [c.name for c in validation_cases()]
        ):
            raise ValueError("Expected ordered development layouts")
        counts = (
            sum(r["contact_ok"] for r in rows),
            sum(r["progress_ok"] for r in rows),
            sum(r["goal"] for r in rows),
            sum("terminal_stand" not in r["veto"] for r in rows),
        )
        complete = sum(r["passed"] for r in rows)
    return complete, {k: v / n for k, v in zip(STAGES, counts, strict=True)}


class RetentionCourse:
    """Promote on development trials only. Keep learning when promotion fails."""

    def __init__(self, task):
        self.task = task
        self.weights = dict.fromkeys(STAGES, 1.0)
        self.champion = None
        self.rate = 1.0
        self.level = 0
        self.streak = 0

    def update(self, report):
        total, rates = physical_rates(self.task, report)
        paper = self.task == "paper"
        rows = report["trials"]
        names = [r["clip" if paper else "name"] for r in rows]
        if paper and set(names) != {f"reference_{i:04d}" for i in range(51)}:
            raise ValueError("Unexpected disposal panel")
        hits = {
            name
            for name, r in zip(names, rows, strict=True)
            if r["paper_deposit_success" if paper else "passed"]
        }
        if len(hits) != total:
            raise ValueError("Inconsistent trial count")
        baseline = self.champion is None
        old = self.champion or set()
        lost = sorted(old - hits)
        # On the larger panel tolerate small replay noise only for a net gain.
        promote = baseline or (len(hits) > len(old) and len(lost) <= len(old) // 10)
        rollback = not promote and bool(lost)
        if promote:
            self.champion = hits
        if rollback:
            self.rate = max(0.125, self.rate * 0.5)
        elif promote and not baseline:
            self.rate = min(1.0, self.rate * 1.25)
        focus = next((s for s in STAGES if rates[s] < 0.85), None)
        if rollback or rates["grasp"] < 0.7:
            self.level = max(0, self.level - 1)
            self.streak = 0
        elif rates["grasp"] >= 0.85 and rates["press"] >= 0.85:
            self.streak += 1
            if self.streak >= 2:
                self.level = min(2, self.level + 1)
                self.streak = 0
        else:
            self.streak = 0
        for key in STAGES:
            target = 1.4 if key == focus else (0.9 if rates[key] >= 0.9 else 1.0)
            old_w = self.weights[key]
            self.weights[key] = round(old_w + max(-0.1, min(0.1, target - old_w)), 2)
        return {
            "iteration": report["iteration"],
            "total": len(rows),
            "complete": total,
            "promote": promote,
            "rollback": rollback,
            "lost": lost,
            "focus": focus or "joint",
            "rates": rates,
            "weights": self.weights.copy(),
            "level": self.level,
            "lr_factor": self.rate,
        }
