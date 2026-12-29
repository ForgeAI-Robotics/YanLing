"""Test one common reduction in motor correction on the last raw proposals."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import torch

from Text2Video.artifacts import sha256, write_json

from .course import resolve_inputs
from .course_review import counts, replay
from .inputs import load
from .monitor import evaluate as develop
from .monitor import link
from .refine_review import verify_selection
from .repeated_course import REPEATS, RepeatedCourse

SCALE = 0.25


def scale_candidate(saved):
    # Export for evaluation only. Scaling occurs before the joint-limit clamp.
    weights = saved["policy"].copy()
    weights["residual_bounds"] = weights["residual_bounds"] * SCALE
    return {"policy": weights, "config": saved["config"], "iteration": saved["iteration"]}


def validate(out, data, summary, workers):
    """Independently compare against the incumbent using development cases only."""
    task = summary["task"]
    mode = "paper" if task == "pedal" else task
    roles = ("incumbent", "quarter")
    expected = {"incumbent": summary["incumbent"], "quarter": summary["candidate"]}
    reports = {role: [] for role in roles}

    def evaluate(pair):
        index, role = pair
        dest = out / role / str(index)
        path = out / (role + ".pt")
        candidate = develop(mode, out, path, data, dest)
        raw = load(dest / "evaluation.json")
        if any(candidate[k] != expected[role][k] for k in ("iteration", "sha256")):
            raise ValueError("Changed validation checkpoint")
        counts(task, raw, candidate["sha256"], "validation")
        return role, raw, sha256(dest / "evaluation.json")

    summary["reviews"] = {role: [] for role in roles}
    pairs = [(index, role) for index in range(REPEATS) for role in roles]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for role, raw, digest in pool.map(evaluate, pairs):
            reports[role].append(raw)
            summary["reviews"][role].append(digest)
    course = RepeatedCourse(mode)
    summary["control"] = course.update(reports["incumbent"])
    decision = course.update(reports["quarter"])
    summary["decision"] = decision
    summary["choice"] = "quarter" if decision["promote"] else "incumbent"
    link(out / (summary["choice"] + ".pt"), out / "selected.pt")
    write_json(out / "summary.json", summary)
    print(task, summary["control"]["repeats"], decision["repeats"], summary["choice"])
    print("Selected controller", out / "selected.pt", flush=True)
    return out


def run(job, workers, development=False):
    req = load(job / "request.json")
    task = req["task"]
    _, data, inputs = resolve_inputs(task)
    selected = verify_selection(job, load(job / "summary.json"))
    last = selected["last"]
    if last["iteration"] != 600 or req["inputs"] != inputs:
        raise ValueError("Mismatched final candidate or references")
    source = job / "evaluation/600/candidate.pt"
    kind = "bound-validation" if development else "bound-review"
    out = job / kind / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    (out / "training").mkdir(parents=True)
    link(job / "training/plant.json", out / "training/plant.json")
    link(job / "request.json", out / "request.json")
    saved = torch.load(source, map_location="cpu", weights_only=False)
    path = out / "quarter.pt"
    torch.save(scale_candidate(saved), path)
    row = {"iteration": 600, "sha256": sha256(path)}
    summary = {
        "task": task,
        "source": last,
        "scale": SCALE,
        "candidate": row,
        "purpose": "development_selection" if development else "frozen_review",
        "reviews": {"quarter": {}},
    }

    if development:
        summary["incumbent"] = selected["retained"]
        link(job / "best.pt", out / "incumbent.pt")
        return validate(out, data, summary, workers)

    def evaluate(index):
        dest = out / "quarter" / str(index)
        metrics, raw = replay(task, data, path, dest, "repeat", row)
        hits = [
            r.get("name", r.get("clip"))
            for r in raw["trials"]
            if r.get("passed", r.get("paper_deposit_success"))
        ]
        return {
            "metrics": metrics,
            "passed": hits,
            "feedback": raw["feedback"],
            "report_sha256": sha256(dest / "evaluation.json"),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, record in enumerate(pool.map(evaluate, range(REPEATS))):
            summary["reviews"]["quarter"][str(i)] = record
            print(task, i, len(record["passed"]), flush=True)
            write_json(out / "progress.json", summary)
    write_json(out / "summary.json", summary)
    return out


def interventions(folder, workers):
    """Run the same three disposal interventions separately from nominal repeats."""
    summary = load(folder / "summary.json")
    path = folder / "quarter.pt"
    row = summary["candidate"]
    _, data, inputs = resolve_inputs("pedal")
    if (
        summary["task"] != "pedal"
        or summary["scale"] != SCALE
        or row["sha256"] != sha256(path)
        or inputs != load(folder / "request.json")["inputs"]
    ):
        raise ValueError("Expected a frozen disposal bound review")
    out = folder / "interventions" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    modes = ("perturbed", "paired_reset", "blocked")

    def evaluate(mode):
        dest = out / mode
        metrics, raw = replay("pedal", data, path, dest, mode, row)
        hits = [r["clip"] for r in raw["trials"] if r["paper_deposit_success"]]
        return {
            "metrics": metrics,
            "passed": hits,
            "report_sha256": sha256(dest / "evaluation.json"),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reviews = dict(zip(modes, pool.map(evaluate, modes), strict=True))
    write_json(out / "summary.json", {"task": "pedal", "candidate": row, "reviews": reviews})
    print({k: len(r["passed"]) for k, r in reviews.items()})
