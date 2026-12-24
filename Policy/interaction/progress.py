"""Collect reference-set evaluations, keeping fixed-budget and selected results separate."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from Text2Video.artifacts import write_json

from .monitor import summarize

TASKS = ("pedal", "paper")
ARMS = ("", "_ppo2", "_noactor", "_nodyn")


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def record(task, path):
    data = load(path)
    if not data:
        return None
    rows = data["clips" if task == "pedal" else "trials"]
    if len(rows) != 51 or len({r["clip"] for r in rows}) != 51:
        raise ValueError(f"Invalid reference panel: {path}")
    result = summarize(task, data)
    result.pop("score")
    result.update(iteration=data["iteration"], source=str(path))
    if task == "pedal":
        result["contact"] = data["right_foot_contacted_pedal"]
        result["contact_15_and_open_finish"] = sum(
            r["longest_consecutive_pedal_contact_frames"] >= 15
            and r["opened_after_contact"]
            and not r["tracking_terminated"]
            for r in rows
        )
        for key in (
            "right_ankle_mean_error_during_reference_open_m",
            "right_ankle_mean_height_error_during_reference_open_m",
        ):
            values = [r[key] for r in rows if r[key] is not None]
            result[key] = sum(values) / len(values) if values else None
        for key in ("one_step_opened_and_stood", "ended_standing", "extra_forward_placements"):
            if key in data:
                result[key] = data[key]
    else:
        result["hand_open"] = data["hand_opening_count"]
        result["falls"] = sum(row["fell"] for row in rows)
    return result


def compare(task, a, b):
    """Use the same clip IDs, initialization cohort and number of environment ticks."""
    if a["iteration"] != b["iteration"]:
        raise ValueError("Different training budgets")

    def labels(entry):
        data = load(Path(entry["source"]))
        if task == "pedal":
            return {
                r["clip"]: r["opened_after_contact"] and not r["tracking_terminated"]
                for r in data["clips"]
            }
        return {r["clip"]: r["success"] for r in data["trials"]}

    left, right = labels(a), labels(b)
    if left.keys() != right.keys() or len(left) != 51:
        raise ValueError("Reference mismatch")
    return {
        "iteration": a["iteration"],
        "world_only": sum(left[k] and not right[k] for k in left),
        "other_only": sum(right[k] and not left[k] for k in left),
        "both": sum(left[k] and right[k] for k in left),
        "neither": sum(not left[k] and not right[k] for k in left),
    }


def scan(root, name):
    run = root / "checkpoints" / name
    task = name.split("_")[0]
    panel = load(run / "panel.json")
    config = load(run / "training/config.json")
    path = run.with_suffix(".log")
    log = path.read_text(errors="replace") if path.exists() else ""
    ticks = re.findall(r"^(?:it|PPO) (\d+).*?updates (\d+).*", log, re.MULTILINE)
    iteration, updates = map(int, ticks[-1]) if ticks else (0, 0)
    if not ticks and name == "paper_course" and "at iteration 21000" in log:
        iteration = 21000
    status = "running" if path.exists() else "queued"
    exits = {
        key: int(run.with_suffix("." + key).read_text().strip())
        for key in ("exit", "watch-exit")
        if run.with_suffix("." + key).is_file() and run.with_suffix("." + key).stat().st_size
    }
    if any(exits.values()):
        status = "error"
    elif len(exits) == 2:
        status = "complete" if "stress" in panel else "incomplete"
    elif "exit" in exits:
        status = "evaluating"
    training = run / "training/plant.json"
    origin = training if training.exists() else run / "matched-plant.json"
    nominal = load(origin).get("sha256")
    measured = {
        str(p.relative_to(run)): load(p)["sha256"]
        for p in run.glob("**/plant.json")
        if p != training
    }
    wrong = [p for p, v in measured.items() if v != nominal]
    rows = {}
    for entry in panel.get("rows", []):
        step = entry["iteration"]
        p = run / "evaluation" / str(step)
        if not (p / "plant.json").exists():
            wrong.append(str(p))
        rows[step] = record(task, p / "evaluation.json")
        if rows[step]["iteration"] != step:
            raise ValueError(f"Unexpected iteration in {p}")
    if wrong:
        status = "audit_error"
    result = {
        "status": status,
        "exits": exits,
        "iteration": iteration,
        "actor_updates": updates,
        "seed": config.get("seed"),
        "environments": config.get("env", {}).get("num_envs"),
        "log": str(path),
        "plant_source": str(origin) if nominal else None,
        "plant": nominal,
        "checks": len(measured),
        "mismatch": wrong,
        "timeline": list(rows.values()),
        "latest": rows[max(rows)] if rows else None,
        "best": panel.get("best"),
        "final": rows.get(24000),
        "stress": panel.get("stress"),
        "missing": panel.get("missing"),
    }
    follow = run.with_suffix(".follow-exit")
    if status == "complete" and name != "paper_course":
        if not follow.exists() or not follow.stat().st_size:
            result["status"] = "supplementary evaluation"
        elif int(follow.read_text()):
            result["status"] = "supplementary evaluation failed"
        elif task == "pedal":
            result["one_step"] = record(task, run / "step/evaluation.json")
    if task == "paper" and result["status"] == "complete":
        result["response_checkpoint"] = "selected" if name == "paper_course" else "final"
        result["response"] = {
            k: record(task, run / k / "evaluation.json")
            for k in ("continuous", "blocked", "combined")
            if (run / k / "evaluation.json").exists() and status == "complete"
        }
    return result, rows


def collect(root):
    result = {
        "updated": datetime.now(timezone.utc).isoformat(),
        "scope": "Training references, one seed. Course has a different initialization. No hardware trials.",
        "controls": {},
        "runs": {},
        "comparisons": {},
        "reference_ankle_excursion": {
            t: load(root / "checkpoints" / t / "reference-audit.json").get("summary") for t in TASKS
        },
    }
    for group in ("initial", "archive", "response"):
        for path in sorted((root / group).glob("*/evaluation.json")):
            if path.parent.name == "step" and not (root / "step.exit").exists():
                continue
            task = "paper" if group == "response" or path.parent.name == "paper" else "pedal"
            result["controls"][group + "/" + path.parent.name] = record(task, path)
    for task in TASKS:
        entries = {}
        for suffix in ARMS:
            name = task + suffix
            result["runs"][name], entries[name] = scan(root, name)
        for other in list(entries)[1:]:
            common = sorted(entries[task].keys() & entries[other].keys())
            if not common:
                continue
            main = result["runs"][task]
            branch = result["runs"][other]
            if (
                main["plant"] != branch["plant"]
                or main["mismatch"]
                or branch["mismatch"]
                or main["environments"] != branch["environments"]
                or main["seed"] != branch["seed"]
            ):
                raise ValueError(f"Incompatible comparison {task}, {other}")
            result["comparisons"][other] = [
                compare(task, entries[task][i], entries[other][i]) for i in common
            ]
    result["runs"]["paper_course"], _ = scan(root, "paper_course")
    write_json(root / "progress.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Policy output directory for the matched runs")
    report = collect(parser.parse_args().root.resolve())
    for name, job in report["runs"].items():
        last = job["latest"] or {}
        print(
            name,
            job["status"],
            job["iteration"],
            "last evaluated",
            last.get("iteration"),
            "opens",
            last.get("opens"),
            "checks",
            job["checks"],
        )
