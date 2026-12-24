"""Adjust reward weights using successive closed-loop physics evaluations."""

STAGES = ("grasp", "press", "deposit", "balance")


class RewardCurriculum:
    def __init__(self):
        self.weights = dict.fromkeys(STAGES, 1.0)
        self.streak = dict.fromkeys(STAGES, 0)
        self.best_complete = 0

    def update(self, report):
        trials = report["trials"]
        complete = report["successful"]
        if len(trials) != 51:
            raise ValueError("Reward updates require the full physical evaluation set")
        self.best_complete = max(self.best_complete, complete)
        rates = {
            "grasp": sum(r["grasp_frames"] >= 0.85 * r["expected_grasp_frames"] for r in trials)
            / len(trials),
            "press": sum(r["lid_opened_by_right_foot"] for r in trials) / len(trials),
            "deposit": sum(
                r["released_after_opening"] and r["final_settled_frames"] >= 15 for r in trials
            )
            / len(trials),
            "balance": sum(not r["fell"] and r["final_stable_frames"] >= 15 for r in trials)
            / len(trials),
        }
        regression = self.best_complete - complete >= 5
        for stage, rate in rates.items():
            if regression or rate < 0.85:
                self.streak[stage] = 0
                self.weights[stage] = 1.0
            elif rate >= 0.90:
                self.streak[stage] += 1
                if self.streak[stage] >= 2:
                    self.weights[stage] = round(max(0.55, self.weights[stage] - 0.10), 2)
            else:
                self.streak[stage] = 0
        return {
            "iteration": report["iteration"],
            "complete": complete,
            "rates": rates,
            "weights": self.weights.copy(),
            "restored_for_regression": regression,
        }
