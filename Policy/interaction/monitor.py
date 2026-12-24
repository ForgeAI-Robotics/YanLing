"""Evaluate numbered checkpoints atomically. Keep best and final separately."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from Text2Video.artifacts import sha256, write_json


def summarize(task, report):
    if report["references"] != 51:
        raise ValueError("Expected all 51 references")
    if task == "pedal":
        rows = report["clips"]
        hits = sum(r["opened_after_contact"] and not r["tracking_terminated"] for r in rows)
        return {
            "opens": report["opened_after_contact"],
            "terminated": report["tracking_terminated"],
            "open_and_finish": hits,
            "peak_over_one": sum(r["lid_peak_rad"] > 1 for r in rows),
            "score": [hits, -report["tracking_terminated"], report["right_foot_contacted_pedal"]],
        }
    rows = report["trials"]
    opens = sum(r["lid_opened_by_right_foot"] for r in rows)
    stand = sum(not r["fell"] and r["final_stable_frames"] >= 15 for r in rows)
    both = sum(r["paper_deposit_success"] and r["success"] for r in rows)
    palm, deposit = report["successful"], report["paper_deposit_success_count"]
    return {
        "opens": opens,
        "aligned_and_stable": palm,
        "deposit_and_stable": deposit,
        "both": both,
        "stand": stand,
        "score": [palm, both, deposit, stand, opens],
    }


def link(src, dest):
    tmp = dest.with_suffix(".link")
    tmp.unlink(missing_ok=True)
    os.link(src, tmp)
    os.replace(tmp, dest)


def evaluate(task, run, checkpoint, data, dest, stress=False):
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / "evaluation.json"
    args = [
        sys.executable,
        "-m",
        "Policy.interaction.evaluate_" + task,
        "--checkpoint",
        str(checkpoint),
        "--data",
        str(data),
        "--output",
        str(output if task == "pedal" else dest),
    ]
    if task == "paper":
        args += ["--report-only"]
        if stress:
            args += ["--perturbed"]
    elif stress:
        args += ["--bin-offset", "0.015", "-0.010", "0.035"]
    for attempt in range(2):
        try:
            with (dest / f"eval-{attempt}.log").open("w") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True)
            result = json.loads(output.read_text())
            return {
                "iteration": result["iteration"],
                "sha256": sha256(checkpoint),
                **summarize(task, result),
            }
        except (subprocess.SubprocessError, OSError, ValueError):
            if attempt:
                raise
            time.sleep(10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["pedal", "paper"])
    p.add_argument("--course", action="store_true")
    p.add_argument("run", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    run = a.run.resolve()
    folder = run / "training"
    state = run / "panel.json"
    status = json.loads(state.read_text()) if state.exists() else {"rows": [], "best": None}
    seen = {row["iteration"] for row in status["rows"]}
    from .reward_curriculum import RewardCurriculum

    curriculum = RewardCurriculum()
    if a.course:
        for step in sorted(seen):
            curriculum.update(
                json.loads((run / "evaluation" / str(step) / "evaluation.json").read_text())
            )
    while True:
        pending = sorted(
            f for f in folder.glob("ckpt_[0-9]*.pt") if int(f.stem.split("_")[1]) not in seen
        )
        if not pending:
            if (run.parent / (run.name + ".exit")).exists() or 24000 in seen:
                break
            time.sleep(10)
            continue
        ckpt = pending[0]
        iteration = int(ckpt.stem.split("_")[1])
        path = run / "evaluation" / str(iteration)
        path.mkdir(exist_ok=True, parents=True)
        snapshot = path / "candidate.pt"
        link(ckpt, snapshot)
        entry = evaluate(a.task, run, snapshot, a.data, path)
        if a.course:
            feedback = curriculum.update(json.loads((path / "evaluation.json").read_text()))
            rates = feedback["rates"]
            # Promote only after opening and stability meet the target.
            if rates["press"] < 0.85 or rates["balance"] < 0.85:
                stage = "press_and_recover"
                weights = [1.0, 1.4, 0.6, 1.2]
            elif entry["aligned_and_stable"] < 41:
                stage = "reach_and_release"
                weights = [1.0, 1.0, 1.5, 1.1]
            else:
                stage = "joint"
                weights = list(feedback["weights"].values())
            entry["next_phase"] = stage
            feedback["weights"] = dict(
                zip(("grasp", "press", "deposit", "balance"), weights, strict=True)
            )
            write_json(folder / "reward_feedback.json", feedback)
            write_json(path / "next_phase.json", feedback)
        if entry["iteration"] != iteration:
            raise RuntimeError("Wrong checkpoint iteration")
        if not status["best"] or entry["score"] > status["best"]["score"]:
            link(snapshot, run / "best.pt")
            status["best"] = entry
        if iteration == 24000:
            link(snapshot, run / "final.pt")
        print(entry, flush=True)
        status["rows"].append(entry)
        write_json(state, status)
        snapshot.unlink()
        seen.add(iteration)
    if 24000 not in seen:
        raise RuntimeError("Training stopped before the fixed budget")
    planned = range(21500, 24001, 500) if a.course else range(1000, 24001, 1000)
    status["missing"] = sorted(set(planned) - seen)
    status["stress"] = evaluate(a.task, run, run / "final.pt", a.data, run / "stress", True)
    write_json(state, status)


if __name__ == "__main__":
    main()
