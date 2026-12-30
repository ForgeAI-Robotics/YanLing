"""Calibrate a trained residual using physical simulation and development cases."""

import fcntl
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from Text2Video.artifacts import sha256, write_json

from .inputs import load
from .monitor import link
from .physical_review import reports
from .repeated_course import REPEATS, RepeatedCourse

STAGES = {
    "servo": (7, 48, 24),
    "grip": (7, 64, 24),
    "joint": (10, 48, 32),
    "aligned": (11, 40, 28),
    "balanced": (12, 40, 36),
    "robust": (12, 32, 42),
    "closure": (10, 32, 42),
}


def paired_check(validation):
    """Compare fixed proposals over independent draws, averaging replicas per case."""
    import numpy as np

    x = np.asarray([v["outcomes"] for v in validation])
    if x.shape != (3, 32, 42) or x.dtype != np.bool_:
        raise ValueError("Missing paired confirmation outcomes")
    # Interleaved pairs are repeated simulations on the same 42 generated cases.
    rates = x.reshape(3, 16, 2, 42).mean(1)
    gain = rates[:, 1] - rates[:, 0]
    groups = gain.reshape(3, 14, 3).mean((0, 1))
    return {
        "mean_gain": float(gain.mean()),
        "group_gains": groups.tolist(),
        "batches": gain.mean(1).tolist(),
        "passed": bool(
            gain.mean() >= 0.03 and groups.min() >= -0.02 and (gain.mean(1) > 0).sum() >= 2
        ),
    }


def next_stage(row, finished, broad_rate=1.0):
    """Use the same budget and gate on every task, including saturated tasks."""
    rate = row["complete"] / row["total"]
    stable = REPEATS * len(row["consistent"]) / row["total"]
    if (
        "balanced" in finished
        and "robust" not in finished
        and (broad_rate < 0.85 or rate < 0.9 or stable < 0.8)
    ):
        return "robust"
    if (
        "robust" in finished
        and "closure" not in finished
        and broad_rate < 0.85
        and "retained_robust" not in finished
    ):
        return "closure"
    if rate >= (0.90 if finished else 0.95) and stable >= 0.8:
        return None
    if not finished and rate >= 0.9:
        return "servo"
    if "grip" not in finished:
        return "grip"
    if "balanced" not in finished:
        return "balanced"
    # Only spend additional rollouts on alternate controllers if the broad
    # calibration did not improve on the hand-only model.
    if "retained_alignment" in finished:
        return None
    if "joint" not in finished:
        return "joint"
    if "aligned" not in finished:
        return "aligned"
    return None


def stages(base, seed, fetch):
    """Only read development reports. Never rank candidates by their final replay."""
    job = base.parent.parent
    old = load(base / "summary.json")
    task = old["task"]
    source = load(job / "request.json")
    course = RepeatedCourse("paper" if task == "pedal" else task)
    choice = old["choice"]
    if choice not in ("incumbent", "quarter") or source["task"] != task:
        raise ValueError("Unknown starting policy")
    selected = base / "selected.pt"
    best = old["candidate" if choice == "quarter" else "incumbent"]
    decision = course.update(
        reports(
            task,
            selected,
            best,
            [base / choice / str(i) for i in range(REPEATS)],
            old["reviews"][choice],
        )
    )
    decisions = {"initial": decision}
    jobs = {}
    broad_rate = 1.0
    while stage := next_stage(course.champion, jobs, broad_rate):
        parent_stage = "balanced" if stage in ("robust", "closure") else "grip"
        folder = fetch(stage, jobs.get(parent_stage))
        if folder is None:
            return {"pending": stage, "decisions": decisions}
        row = load(folder / "selection.json")
        parent = folder.parent.parent
        req = load(parent / "request.json")
        if (
            row["seed"] != seed
            or row["task"] != task
            or req["inputs"] != source["inputs"]
            or req["phase"] != "phase-search"
            or req["code_digest"] != sha256(Path(__file__).with_name("phase_search.py"))
            or req["task"] != task
            or req["seed"] != seed
            or Path(req["source"]).resolve() != (job / "evaluation/600/candidate.pt").resolve()
            or parent.parent.parent.name != stage + "-search"
            or (req["rounds"], req["population"], req["cases"]) != STAGES[stage]
        ):
            raise ValueError("Mismatched experiment")
        if stage in ("joint", "aligned", "balanced", "robust", "closure") and (
            req["parent"]["digest"] != sha256(jobs[parent_stage] / "summary.json")
        ):
            raise ValueError("Unmatched coarse fit")
        candidate = parent / "candidate.pt"
        if Path(row["checkpoint"]).resolve() != candidate.resolve():
            raise ValueError("Unmatched frozen model")
        dirs = [folder / "development" / str(i) for i in range(REPEATS)]
        previous = course.champion
        current = course.update(reports(task, candidate, row, dirs))
        fit = load(parent / "summary.json")
        if fit["sha256"] != row["sha256"] or fit["purpose"] != "training_only":
            raise ValueError("Unverified physical fit")
        if stage == "balanced":
            index = fit["candidates"].index(fit["gains"])
            broad_rate = fit["passed"][index] / fit["total"]
            current["training_rate"] = broad_rate
        if stage in ("robust", "closure"):
            evidence = paired_check(fit["matched_validation"])
            current["matched"] = evidence
            no_loss = (
                current["gain"] >= 0
                and len(current["consistent"]) >= len(previous["consistent"])
                and len(current["majority"]) >= len(previous["majority"])
            )
            matches_parent = selected == jobs[parent_stage] / "candidate.pt"
            # At the development ceiling, require improvement on independent
            # paired validation with no loss on the original development cases.
            current["promote"] = evidence["passed"] and (
                current["promote"] or (matches_parent and no_loss)
            )
            if current["promote"]:
                course.champion = {k: current[k] for k in previous}
            else:
                course.champion = previous
        if current["promote"]:
            selected, best = candidate, row
        decisions[stage] = dict(current, checkpoint=str(candidate), sha256=row["sha256"])
        jobs[stage] = parent
        if stage == "robust" and current["promote"]:
            jobs["retained_robust"] = parent
        if stage in ("balanced", "robust", "closure") and current["promote"]:
            jobs["retained_alignment"] = parent
    return {
        "task": task,
        "decisions": decisions,
        "seed": seed,
        "selected": str(selected),
        "iteration": best["iteration"],
        "sha256": best["sha256"],
        "development": course.champion,
        "development_target_met": course.champion["complete"] >= 0.90 * course.champion["total"]
        and REPEATS * len(course.champion["consistent"]) >= 0.8 * course.champion["total"],
    }


def bind_checkpoint(dest, selected):
    """Retain the task request and plant so the local checkpoint is replayable."""
    from shutil import copyfile

    checkpoint = Path(selected["selected"])
    retained = dest / "selected.pt"
    if sha256(retained) != selected["sha256"] or sha256(checkpoint) != selected["sha256"]:
        raise ValueError("Unmatched retained checkpoint")
    req = load(checkpoint.parent / "request.json")
    if req["task"] != selected["task"] or req["method"] != "interaction.world":
        raise ValueError("Unmatched replay metadata")
    (dest / "training").mkdir(exist_ok=True)
    for name in ("request.json", "training/plant.json"):
        src = checkpoint.parent / name
        if not (dest / name).exists():
            copyfile(src, dest / name)
        if sha256(src) != sha256(dest / name):
            raise ValueError("Unexpected replay context")
    return retained


def run(task, base, seed, reuse=False, confirm=False):
    """Run stages serially to free the simulator between fits and their reviews."""
    from .course import resolve_inputs
    from .physical_review import confirm as confirm_seed
    from .physical_review import replay_selected, review
    from .refine_review import verify_selection

    base = Path(base).resolve(strict=True)
    job = base.parent.parent
    native, data, inputs = resolve_inputs(task)
    if (
        base.parent.name != "bound-validation"
        or job.parent.parent != (native.parent / "repeated-refinement").resolve()
    ):
        raise ValueError("Expected a bound validation from this dataset")
    req = load(job / "request.json")
    old = load(base / "summary.json")
    if (
        old["purpose"] != "development_selection"
        or task != old["task"]
        or req["inputs"] != inputs
        or old["source"] != verify_selection(job, load(job / "summary.json"))["last"]
    ):
        raise ValueError("Inconsistent incumbent, inputs, or training run")
    workers = int(os.environ.get("YANLING_REVIEW_WORKERS", "1"))
    if workers not in (1, 2, 3):
        raise ValueError("Select 1 to 3 replay workers")

    if confirm:
        return confirm_seed(base / "physical-course", task, workers)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    dest = base / "physical-course" / f"seed-{seed}" / stamp
    dest.mkdir(parents=True)

    def fetch(stage, grip):
        work = base / "calibration" / (stage + "-search") / f"seed-{seed}"
        work.mkdir(parents=True, exist_ok=True)
        if reuse:
            with (work / "fit.lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                found = list(work.glob("*Z/frozen/*Z/selection.json"))
                fits = list(work.glob("*Z/summary.json"))
        before = set(work.glob("*Z"))
        if reuse:
            if len(found) > 1 or len(fits) > 1:
                raise ValueError("Multiple proposals with this seed and stage")
            if found:
                return found[0].parent
            if fits:
                return review(fits[0].parent, workers)
        rounds, population, cases = STAGES[stage]
        options = {
            "servo": ["--servo"],
            "grip": ["--grip"],
            "joint": ["--joint", str(grip)],
            "aligned": ["--align", str(grip)],
            "balanced": ["--balanced", str(grip)],
            "robust": ["--robust", str(grip)],
            "closure": ["--closure", str(grip)],
        }
        command = [
            sys.executable,
            "-m",
            "Policy.interaction.phase_search",
            str(base),
            "--seed",
            str(seed),
            "--population",
            str(population),
            "--cases",
            str(cases),
            "--rounds",
            str(rounds),
            *options[stage],
        ]
        subprocess.run(command, check=True)
        (candidate,) = set(work.glob("*Z")) - before
        return review(candidate, workers)

    selected = stages(base, seed, fetch)
    selected["validation_sha256"] = sha256(base / "summary.json")
    checkpoint = Path(selected["selected"])
    if sha256(checkpoint) != selected["sha256"]:
        raise ValueError("Modified retained checkpoint")
    link(checkpoint, dest / "selected.pt")
    write_json(dest / "selection.json", selected)
    retained = bind_checkpoint(dest, selected)
    replay_selected(dest, selected, data, retained, workers, interventions=task == "pedal")
    print("Physical course", dest, flush=True)
    return dest
