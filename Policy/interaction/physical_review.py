"""Audit the frozen development winner without selecting on comparison results."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from Text2Video.artifacts import sha256, write_json

from .course import resolve_inputs
from .course_review import counts, replay
from .inputs import load
from .monitor import evaluate
from .repeat_report import summarize
from .repeated_course import REPEATS, aggregate


def reports(task, checkpoint, record, folders, hashes=None):
    digest = sha256(checkpoint)
    if digest != record["sha256"] or len(folders) != REPEATS:
        raise ValueError("Unexpected candidate or repeat count")
    files = [p / "evaluation.json" for p in folders]
    if hashes is not None and hashes != [sha256(p) for p in files]:
        raise ValueError("Modified development report")
    trials = []
    for file in files:
        raw = load(file)
        counts(task, raw, digest, "validation")
        if raw["iteration"] != record["iteration"]:
            raise ValueError("Mismatched policy iteration")
        if task == "pedal" and (
            sha256(Path(raw["checkpoint"])) != digest
            or raw["mask_objects"]
            or raw["perturbed"]
            or raw["blocked"]
            or len(raw["trials"]) != 51
        ):
            raise ValueError("Unmatched disposal policy or evaluation mode")
        trials.append(raw)
    return trials


def review(job, workers=1):
    job = job.resolve()
    req, summary = load(job / "request.json"), load(job / "summary.json")
    task = req["task"]
    _, data, inputs = resolve_inputs(task)
    if inputs != req["inputs"] or task != summary["task"] or req["seed"] != summary["seed"]:
        raise ValueError("Unmatched run inputs")
    source = Path(req["source"])
    out = job / "frozen" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    mode = "paper" if task == "pedal" else task
    if (
        req["phase"] != "phase-search"
        or sha256(source) != req["teacher"]["sha256"]
        or sha256(job / "candidate.pt") != summary["sha256"]
    ):
        raise ValueError("Unexpected phase search source")
    checkpoint = job / "candidate.pt"
    row = {k: summary[k] for k in ("iteration", "sha256")}

    def validate(index):
        dest = out / "development" / str(index)
        candidate = evaluate(mode, job, checkpoint, data, dest)
        raw = load(dest / "evaluation.json")
        if any(candidate[k] != v for k, v in row.items()):
            raise ValueError("Changed candidate")
        counts(task, raw, row["sha256"], "validation")
        return raw

    with ThreadPoolExecutor(max_workers=workers) as pool:
        development = aggregate(mode, list(pool.map(validate, range(REPEATS))))
    audit = {"phase_search": True, "development": development}
    if sha256(checkpoint) != row["sha256"]:
        raise ValueError("Unexpected selected model")
    record = {
        "task": task,
        "seed": req["seed"],
        "phase": req["phase"],
        "checkpoint": str(checkpoint),
        "sha256": row["sha256"],
        "iteration": row["iteration"],
        "audit": audit,
    }
    write_json(out / "selection.json", record)
    print("Locked winner", task, row["iteration"], audit["development"]["repeats"], flush=True)

    return out


def replay_selected(out, record, data, checkpoint, workers, interventions):
    task, row = record["task"], record

    def trial(name):
        dest = out / name
        metrics, raw = replay(task, data, checkpoint, dest, name, row)
        key = "paper_deposit_success" if task == "pedal" else "passed"
        hits = [r.get("name", r.get("clip")) for r in raw["trials"] if r[key]]
        return {"passed": hits, "metrics": metrics, "sha256": sha256(dest / "evaluation.json")}

    names = [f"repeat_{i + 1}" for i in range(REPEATS)]
    if task == "pedal" and interventions:
        names.extend(["perturbed", "paired_reset", "blocked"])
    reports = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, item in zip(names, pool.map(trial, names), strict=True):
            reports[name] = item
            write_json(out / "progress.json", reports)
            print(name, len(item["passed"]), "/51", flush=True)
    scores = summarize(task, [reports[n]["passed"] for n in names[:REPEATS]])
    write_json(out / "summary.json", dict(record, reports=reports, scores=scores))
    print("Frozen physical review", out, flush=True)
    return out


def rank(selection):
    dev = selection["development"]
    return (
        dev["complete"] / dev["total"],
        len(dev["consistent"]),
        min(dev["repeats"]),
        -selection["seed"],
    )


def confirm(root, task, workers):
    from .physical_course import bind_checkpoint

    candidates = []
    validation = sha256(root.parent / "summary.json")
    for group in sorted(root.glob("seed-*")):
        runs = sorted(group.glob("*Z"))
        if not runs or not (runs[-1] / "summary.json").is_file():
            raise ValueError(f"Unfinished course {group}")
        path = runs[-1] / "selection.json"
        record = load(path)
        completed = load(runs[-1] / "summary.json")
        if any(completed.get(k) != v for k, v in record.items()):
            raise ValueError("Selection changed after replay")
        if record["validation_sha256"] != validation:
            raise ValueError("Unmatched bound validation")
        if group.name != f"seed-{record['seed']}":
            raise ValueError("Seed identity mismatch")
        candidates.append((path, record))
    if not candidates:
        raise ValueError("No completed calibration seeds")
    path, selection = max(candidates, key=lambda pair: rank(pair[1]))
    if selection["task"] != task:
        raise ValueError("Mismatched adapter")
    _, data, inputs = resolve_inputs(task)
    for run, entry in candidates:
        local = bind_checkpoint(run.parent, entry)
        req = load(local.parent / "request.json")
        if req["task"] != task or req["inputs"] != inputs:
            raise ValueError("Mixed reference bank")
    dest = root / "confirmation" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    dest.mkdir(parents=True)
    checkpoint = path.parent / "selected.pt"
    record = dict(
        selection,
        checkpoint=str(checkpoint),
        pool=[{"file": str(p), "digest": sha256(p), "rank": rank(r)} for p, r in candidates],
    )
    write_json(dest / "selection.json", record)
    replay_selected(dest, record, data, checkpoint, workers, interventions=task == "pedal")
    print("Confirmed", task, selection["seed"], dest, flush=True)
    return dest
