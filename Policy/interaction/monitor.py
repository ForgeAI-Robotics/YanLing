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
    if task != "paper":
        raise ValueError("Expected a disposal report")
    rows = report["trials"]
    opens = sum(r["lid_opened_by_right_foot"] for r in rows)
    stand = sum(not r["fell"] and r["final_stable_frames"] >= 15 for r in rows)
    aligned = [r.get("aligned_and_stable", r["success"]) for r in rows]
    both = sum(r["paper_deposit_success"] and a for r, a in zip(rows, aligned, strict=True))
    palm, deposit = sum(aligned), report["paper_deposit_success_count"]
    return {
        "opens": opens,
        "aligned_and_stable": palm,
        "deposit_and_stable": deposit,
        "both": both,
        "stand": stand,
        "score": [deposit],
    }


def link(src, dest):
    tmp = dest.with_suffix(".link")
    tmp.unlink(missing_ok=True)
    os.link(src, tmp)
    os.replace(tmp, dest)


def evaluate(task, run, checkpoint, data, dest, stress=False):
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / "evaluation.json"
    if task in ("jug", "bag", "panel"):
        args = [
            sys.executable,
            "-m",
            "Policy.interaction.evaluate_manipulation",
            task,
            str(run),
            str(checkpoint),
            str(dest),
            "--validation",
        ]
    elif task == "paper":
        args = [
            sys.executable,
            "-m",
            "Policy.interaction.evaluate_paper",
            "--checkpoint",
            str(checkpoint),
            "--data",
            str(data),
            "--output",
            str(dest),
            "--report-only",
        ]
        if stress:
            args += ["--perturbed"]
    else:
        raise ValueError("Unknown validation adapter")
    for attempt in range(2):
        try:
            with (dest / f"eval-{attempt}.log").open("w") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True)
            result = json.loads(output.read_text())
            if task in ("jug", "bag", "panel"):
                from .conditions import validation_cases

                rows = result["trials"]
                if (
                    [r["name"] for r in rows] != [c.name for c in validation_cases()]
                    or result["sha256"] != sha256(checkpoint)
                    or result["mode"] != "validation"
                ):
                    raise ValueError("Incomplete manipulation review")
                passed = sum(r["passed"] for r in rows)
                goals = sum(r["goal"] for r in rows)
                return {
                    "iteration": result["iteration"],
                    "sha256": result["sha256"],
                    "passed": passed,
                    "total": len(rows),
                    "goals": goals,
                    "score": [passed, goals, -sum(len(r["veto"]) for r in rows)],
                }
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
    p.add_argument("task", choices=["paper", "jug", "bag", "panel"])
    p.add_argument("--course", action="store_true")
    p.add_argument("run", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    run = a.run.resolve()
    from .course import BOUNDARY, END

    foundation = run.name == "foundation"
    last = BOUNDARY if foundation else END
    folder = run / "training"
    state = run / "panel.json"
    status = json.loads(state.read_text()) if state.exists() else {"rows": [], "best": None}
    seen = {row["iteration"] for row in status["rows"]}
    from .reward_curriculum import RewardCurriculum

    curriculum = RewardCurriculum(a.task)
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
            if last in seen:
                break
            if (run.parent / (run.name + ".exit")).exists():
                # A last checkpoint may have appeared between glob and exit.
                if (folder / f"ckpt_{last:07d}.pt").exists():
                    continue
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
            entry["next_phase"] = feedback["focus"]
            write_json(folder / "reward_feedback.json", feedback)
            write_json(path / "next_phase.json", feedback)
        if entry["iteration"] != iteration:
            raise RuntimeError("Wrong checkpoint iteration")
        if not status["best"] or entry["score"] > status["best"]["score"]:
            link(snapshot, run / "best.pt")
            status["best"] = entry
        if run.name == "continuation":
            candidates = run / "candidates"
            candidates.mkdir(exist_ok=True)
            link(snapshot, candidates / f"{iteration}.pt")
        if iteration == last:
            link(snapshot, run / "final.pt")
        print(entry, flush=True)
        status["rows"].append(entry)
        write_json(state, status)
        snapshot.unlink()
        seen.add(iteration)
    if last not in seen:
        raise RuntimeError("Training stopped before the fixed budget")
    planned = range(1000, last + 1, 1000)
    if run.name == "continuation" or (a.course and not foundation):
        planned = range(21500 if run.name == "continuation" else 500, 24001, 500)
    status["missing"] = sorted(set(planned) - seen)
    if not foundation and a.task == "paper":
        status["stress"] = evaluate(a.task, run, run / "final.pt", a.data, run / "stress", True)
    write_json(state, status)


if __name__ == "__main__":
    main()
