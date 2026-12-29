"""Compare a frozen starting policy, the last proposal and the retained policy."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from Text2Video.artifacts import sha256, write_json

from .course import resolve_inputs
from .course_review import counts, replay
from .inputs import load
from .monitor import link
from .repeated_course import REPEATS, RepeatedCourse
from .reward_curriculum import RetentionCourse


def verify_selection(job, summary):
    """Reconstruct every selection decision without using the comparison cases."""
    task = summary["task"]
    repeated = summary.get("selection") == "repeated-development"
    course = (RepeatedCourse if repeated else RetentionCourse)("paper" if task == "pedal" else task)
    cfg = load(job / "training/config.json")
    interval = cfg["schedule"]["checkpoint_interval"]
    stop = cfg["schedule"]["total_iterations"]
    expected = list(range(0, stop + 1, interval))
    reviews = summary["reviews"]
    if (
        not summary["frozen_prior_verified"]
        or summary["planned"] != stop
        or cfg["reward_profile"] != "contact-v2"
        or [r["candidate"]["iteration"] for r in reviews] != expected
    ):
        raise ValueError("Expected a complete contact refinement")
    best = None
    for record in reviews:
        row = record["candidate"]
        step = row["iteration"]
        dest = job / "evaluation" / str(step)
        if sha256(dest / "candidate.pt") != row["sha256"]:
            raise ValueError("Unexpected development checkpoint")
        folders = [dest / f"repeat-{i}" for i in range(REPEATS)] if repeated else [dest]
        reports = [load(folder / "evaluation.json") for folder in folders]
        for raw in reports:
            counts(task, raw, row["sha256"], "validation")
            if raw["iteration"] != step:
                raise ValueError("Unexpected evaluation iteration")
        decision = course.update(reports if repeated else reports[0])
        if repeated and (
            row["repeats"] != decision["repeats"] or row["total"] != decision["total"]
        ):
            raise ValueError("Incorrect repeated development scores")
        if decision["promote"]:
            best = row
        if (
            raw["iteration"] != step
            or decision != record["decision"]
            or decision["complete"] != row["score"][0]
            or record["retained"] != best["iteration"]
        ):
            raise ValueError("Development selection disagrees with physical trials")
    if summary["best"] != best or sha256(job / "best.pt") != best["sha256"]:
        raise ValueError("Unexpected retained checkpoint")
    return {"initial": reviews[0]["candidate"], "last": reviews[-1]["candidate"], "retained": best}


def verify_updates(source, initial, final):
    """Audit saved weights before any comparison rollouts."""
    import torch

    def read(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    prior = read(source)["policy"]
    start, end = read(initial), read(final)
    for checkpoint in (start, end):
        if checkpoint["bin_memory"].requires_grad or checkpoint["bin_return"].requires_grad:
            raise ValueError("The physical sampler retained a gradient")
        if not all(torch.equal(v, checkpoint["policy"][k]) for k, v in prior.items()):
            raise ValueError("The frozen prior changed")
    changed = {}
    for part in ("correction", "contact_head", "wm", "critic"):
        key = part if part in ("wm", "critic") else "policy"
        changed[part] = sum(
            not torch.equal(v, end[key][name])
            for name, v in start[key].items()
            if key != "policy" or name.startswith(part + ".")
        )
    if not all(changed.values()):
        raise ValueError("Missing parameter updates")
    return changed


def review(job, workers=1):
    summary = load(job / "summary.json")
    req = load(job / "request.json")
    task = summary["task"]
    _, data, inputs = resolve_inputs(task)
    source = Path(req["source"])
    if (
        task != req["task"]
        or inputs != req["inputs"]
        or sha256(source) != summary["source_sha256"]
        or req["source_review"]["sha256"] != summary["source_sha256"]
    ):
        raise ValueError("Unmatched training inputs")
    selected = verify_selection(job, summary)
    first = job / "training/initial.pt"
    last = job / "training" / f"ckpt_{summary['planned']:07d}.pt"
    checkpoints = {"initial": first, "last": last, "retained": job / "best.pt"}
    unique = {}
    for role, row in selected.items():
        path = checkpoints[role]
        if sha256(path) != row["sha256"]:
            raise ValueError("Unexpected policy digest")
        if row["iteration"] not in unique:
            if path.parent != job:
                link(path, job / path.name)
            unique[row["iteration"]] = (job / path.name, row)
    folder = job / "comparison" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    result = {
        "task": task,
        "selected": selected,
        "changed_tensors": verify_updates(source, first, last),
        "reviews": {},
    }
    modes = ["repeat_1", "repeat_2", "repeat_3"]
    if task == "pedal":
        modes.extend(["perturbed", "paired_reset", "blocked"])

    def run_case(pair):
        mode, step = pair
        path, row = unique[step]
        dest = folder / str(step) / mode
        metrics, raw = replay(task, data, path, dest, mode, row)
        return mode, step, dest, metrics, raw

    cases = [(mode, step) for mode in modes for step in unique]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for mode, step, dest, metrics, raw in pool.map(run_case, cases):
            if task == "pedal":
                hits = [r["clip"] for r in raw["trials"] if r["paper_deposit_success"]]
            else:
                hits = [r["name"] for r in raw["trials"] if r["passed"]]
            result["reviews"].setdefault(str(step), {})[mode] = {
                "metrics": metrics,
                "feedback": raw["feedback"],
                "passed": hits,
                "report_sha256": sha256(dest / "evaluation.json"),
            }
            print(task, step, mode, len(hits), "/", len(raw["trials"]), flush=True)
            write_json(folder / "progress.json", result)
    write_json(folder / "summary.json", result)
    return folder
